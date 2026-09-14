// =============================================================================
// Phase-3D production HTP KV-append adapter.
//
//   extern "C" uint32_t tq_kv_append_htp(const TqKvAppendInvocation*)
//
// Runs the byte-exact 3B/3C HTP kernels (examples.OpPackage::TqKvAppendFp16 /
// ::TqKvAppendTq4) on the S26 HTP, writing packed payload (+ TQ4 fp16 norm
// metadata) in place into the application-owned rpcmem/ION KV allocation via
// QnnMemHtp shared-buffer memhandles at the CURRENT_PACKED slot offsets.
//
// Contract:
//   * Validation is delegated to tq_kv_append_validate() in
//     runtime/turboquant_full_model.cpp,
//     which runs EXACTLY the checks tq_kv_append_cpu runs (descriptor, geometry,
//     element counts, collect_performance, committed position, capacity
//     overflow, TQ4 transform pointers/signs_count/codebook). One contract, no
//     drift. Only after it passes does this file dereference any transform.
//   * It NEVER calls tq_kv_append_cpu and NEVER falls back to CPU. Every failure
//     returns a non-OK status with an error_message.
//
// Failure contract (logical commit, not byte rollback):
//   Head mode issues kv_heads*2 sequential executes; layer mode issues one
//   all-head K/V execute. Either mode may have written part of the uncommitted
//   slot when execution fails. That is deliberate: the guarantee is logical,
//   not a byte
//   rollback of the whole allocation, and copying the plane to undo it would
//   cost more than it is worth. Concretely, on any failure:
//     * committed sequence metadata (committed_tokens / generation) is
//       unchanged -- this kernel never writes it at all;
//     * every already-committed token region is unchanged, because writes only
//       ever target slots at position >= committed_tokens;
//     * the application runs neither attention nor the metadata commit;
//     * a retry rewrites the whole target slot range, so a completed retry is
//       byte-identical to a clean first attempt.
//   Everything that CAN be checked before the first execute IS checked first
//   (descriptor, geometry, capacity, transforms, and value/transform
//   finiteness), so a rejected -- as opposed to a mid-execute-failed -- append
//   performs no payload write at all.
//   * It writes packed payload + TQ4 norm metadata only -- never
//     sequence_length / committed_tokens / generation. The application commits
//     those after append AND attention both succeed.
//   * No C++ exception escapes: every extern "C" entry point has a top-level
//     catch-all.
//
// Lifetime (accurate, not aspirational):
//   * PERSISTENT for the life of a Session (keyed by KV allocation identity):
//     QNN backend, device, context, op-package registration, composed+finalized
//     graphs, and the FP32 *input* rpcmem buffers together with their
//     memhandles (one set per {encoding, rows}).
//   * Head mode keeps its existing transient current-slot output registrations.
//     Layer mode preregisters the caller's explicit finite (rows, position)
//     schedule, bounded to 65,536 handles. Every output is a fully written
//     current chunk for one head, never an output-only whole-cache plane.
//     Thus QNN output materialization cannot overwrite committed history.
//   * No QNN handle / memhandle / fd / raw pointer is ever stored in the
//     persistent KV header. The KV fd is recovered on demand from
//     rpcmem_to_fd(allocation_base).
//   * Teardown order (Session dtor), per the QAIRT samples and header lifetime
//     rules: deregister memhandles (context still alive) -> free their rpcmem ->
//     QnnModel_freeGraphsInfo -> QnnContext_free -> dlclose model libs ->
//     QnnDevice_free -> QnnBackend_free -> QnnLog_free -> dlclose backend.
//
// Not thread-safe: the registry is process-local and assumes the single-threaded
// decode loop of turboquant_full_model.
// =============================================================================
#include "QnnInterface.h"
#include "QnnBackend.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnLog.h"
#include "QnnMem.h"
#include "QnnTensor.h"
#include "QnnTypes.h"
#include "HTP/QnnHtpMem.h"
#include "turboquant_custom_op_api.h"
#include "tq_kv_append_slots_api.h"

#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <tuple>
#include "tq_mem_registration.h"
#include <utility>
#include <vector>

// Shared validation entry point (runtime/turboquant_full_model.cpp) -- the same checks the
// CPU kernel performs before it writes anything.
extern "C" uint32_t tq_kv_append_validate(const TqKvAppendInvocation* invocation);

namespace {

// ---- qnn_wrapper_api GraphInfo ABI (share/QNN/converter/jni) ----------------
extern "C" {
struct GraphInfo {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
};
}
using GraphInfoPtr = GraphInfo*;
using ComposeFn = int (*)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE,
                          Qnn_ContextHandle_t, const void**, uint32_t,
                          GraphInfoPtr**, uint32_t*, bool, QnnLog_Callback_t,
                          QnnLog_Level_t);
using FreeGraphsFn = int (*)(GraphInfoPtr**, uint32_t);

using RpcAllocFn = void* (*)(int, uint32_t, int);
using RpcFreeFn = void (*)(void*);
using RpcToFdFn = int (*)(void*);
constexpr int kRpcHeapSystem = 25;      // RPCMEM_HEAP_ID_SYSTEM
constexpr uint32_t kRpcFlags = 1;       // RPCMEM_DEFAULT_FLAGS

Qnn_DataType_t tDataType(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType;
}
uint32_t tRank(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
}
uint32_t* tDims(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
}
void tSetMem(Qnn_Tensor_t& t, Qnn_MemHandle_t h) {
  if (t.version == QNN_TENSOR_VERSION_1) {
    t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t.v1.memHandle = h;
  } else {
    t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t.v2.memHandle = h;
  }
}
void qnnLogCb(const char*, QnnLog_Level_t, uint64_t, va_list) {}

bool kernel_diagnostic_logging_requested(bool* requested, std::string* why) {
  *requested = false;
  const char* enabled = std::getenv("TQ_KERNEL_DIAGNOSTIC_LOG");
  if (enabled == nullptr || std::strcmp(enabled, "0") == 0) return true;
  if (std::strcmp(enabled, "1") != 0) {
    *why = "TQ_KERNEL_DIAGNOSTIC_LOG must be 0, 1, or unset";
    return false;
  }
  const char* profile = std::getenv("TQ_DECODER_LAYER_PROFILE");
  if (profile == nullptr || std::strcmp(profile, "detailed") != 0) {
    *why = "TQ_KERNEL_DIAGNOSTIC_LOG=1 requires TQ_DECODER_LAYER_PROFILE=detailed";
    return false;
  }
  *requested = true;
  return true;
}

// The integrated decoder borrows this adapter's backend. Capture its diagnostic
// messages here, not on the independent projection runtime's backend. Serialize
// complete messages without fixed-size truncation or C++ callback exceptions.
void kernel_diagnostic_log_callback(const char* format, QnnLog_Level_t,
                                    uint64_t, va_list arguments) noexcept {
  flockfile(stderr);
  if (format == nullptr) {
    std::fputs("TQ_KERNEL_DIAG_CAPTURE_ERROR reason=null_format", stderr);
  } else if (std::vfprintf(stderr, format, arguments) < 0) {
    std::fputs("\nTQ_KERNEL_DIAG_CAPTURE_ERROR reason=write_failed", stderr);
  }
  std::fputc('\n', stderr);
  funlockfile(stderr);
}

// ---- deployment configuration ----------------------------------------------
struct Config {
  std::string backend, arm_pkg, v81_pkg;
  std::string provider = "exampleInterfaceProvider";
  std::string model_fp16_decode, model_fp16_prefill;
  std::string model_tq4_decode, model_tq4_prefill;
  std::string model_layer_fp16_decode, model_layer_fp16_prefill;
  std::string model_layer_tq4_decode, model_layer_tq4_prefill;
  // Shared-handle mode: the host process already owns a QNN backend/device
  // (the full-model runner's linear runtime).  The adapter then only creates
  // its own context + graphs on those handles -- one backend, one device,
  // N contexts -- instead of a second in-process backend/device, which the
  // HTP stack rejects at QnnContext_create.
  const QnnInterface_t* shared_provider = nullptr;
  Qnn_BackendHandle_t shared_backend = nullptr;
  Qnn_DeviceHandle_t shared_device = nullptr;
  uint32_t granularity = TQ_EXECUTION_GRANULARITY_HEAD;
  bool set = false;
};
Config g_cfg;

// ---- counters (verification evidence; see docs for exact meaning) ----------
struct Counters {
  uint64_t htp_append_calls = 0;
  uint64_t graph_executes = 0;
  uint64_t input_copies = 0;            // FP32 host->rpcmem input copies
  uint64_t input_copy_bytes = 0;
  uint64_t kv_output_staging_copies = 0;  // structurally 0: never incremented
  uint64_t persistent_mem_registrations = 0;  // input buffers, once per set
  uint64_t transient_mem_registrations = 0;   // KV output slots, per append
  uint64_t sessions_created = 0;
  uint64_t rejected_calls = 0;
  uint64_t execute_ns = 0;        // time inside QnnGraph_execute
  uint64_t input_copy_ns = 0;     // time staging FP32 inputs into rpcmem
  uint64_t append_total_ns = 0;   // whole tq_kv_append_htp body
};

using PerfClock = std::chrono::steady_clock;
uint64_t ns_since(const PerfClock::time_point& start) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(PerfClock::now() - start)
          .count());
}
Counters g_counters;

// ---- fault injection (verification builds only) ----------------------------
// TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES=N reports a failure after exactly N
// successful graphExecute calls.  This exercises the "partial uncommitted slot
// write, no application commit, byte-exact retry" contract without making the
// physical HTP execute count disagree with the counter.  The production runner
// is compiled without TQ_KV_APPEND_FAULT_INJECTION, so environment variables
// cannot perturb a deployed append.
#ifdef TQ_KV_APPEND_FAULT_INJECTION
int64_t fail_after_executes() {
  const char* raw = getenv("TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES");
  if (raw == nullptr || raw[0] == '\0') return -1;
  char* end = nullptr;
  const long long parsed = std::strtoll(raw, &end, 10);
  if (end == nullptr || *end != '\0' || parsed <= 0) return -1;
  return static_cast<int64_t>(parsed);
}
#endif

// ---- rpcmem ----------------------------------------------------------------
void* g_rpc = nullptr;
RpcAllocFn g_alloc = nullptr;
RpcFreeFn g_free = nullptr;
RpcToFdFn g_tofd = nullptr;

bool ensure_rpc() {
  // dlopen at most once: a second dlopen would overwrite (and leak) g_rpc if a
  // previous attempt loaded the library but failed to resolve a symbol.
  if (g_rpc == nullptr) {
    g_rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (g_rpc == nullptr) return false;
    g_alloc = reinterpret_cast<RpcAllocFn>(dlsym(g_rpc, "rpcmem_alloc"));
    g_free = reinterpret_cast<RpcFreeFn>(dlsym(g_rpc, "rpcmem_free"));
    g_tofd = reinterpret_cast<RpcToFdFn>(dlsym(g_rpc, "rpcmem_to_fd"));
  }
  return g_alloc != nullptr && g_free != nullptr && g_tofd != nullptr;
}

// RAII rpcmem allocation.
class RpcBuf {
 public:
  RpcBuf() = default;
  RpcBuf(const RpcBuf&) = delete;
  RpcBuf& operator=(const RpcBuf&) = delete;
  ~RpcBuf() { reset(); }
  void reset() {
    if (ptr_ != nullptr && g_free != nullptr) g_free(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
  }
  bool alloc(uint64_t bytes) {
    reset();
    if (bytes == 0 ||
        bytes > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    if (!ensure_rpc()) return false;
    ptr_ = g_alloc(kRpcHeapSystem, kRpcFlags, static_cast<int>(bytes));
    if (ptr_ == nullptr) return false;
    bytes_ = bytes;
    return true;
  }
  void* get() const { return ptr_; }
  uint64_t bytes() const { return bytes_; }
  int fd() const { return (ptr_ != nullptr && g_tofd != nullptr) ? g_tofd(ptr_) : -1; }

 private:
  void* ptr_ = nullptr;
  uint64_t bytes_ = 0;
};

struct Session;  // fwd

// RAII memhandle: deregisters on every exit path, including exceptions.
class MemHandle {
 public:
  MemHandle() = default;
  MemHandle(const MemHandle&) = delete;
  MemHandle& operator=(const MemHandle&) = delete;
  ~MemHandle() { reset(); }
  void adopt(const QNN_INTERFACE_VER_TYPE* q, Qnn_MemHandle_t h) {
    reset();          // never overwrite (and leak) a live handle
    q_ = q;
    h_ = h;
  }
  void reset() {
    if (q_ != nullptr && h_ != nullptr) {
      Qnn_MemHandle_t tmp = h_;
      q_->memDeRegister(&tmp, 1);
    }
    h_ = nullptr;
  }
  Qnn_MemHandle_t get() const { return h_; }
  bool valid() const { return h_ != nullptr; }

 private:
  const QNN_INTERFACE_VER_TYPE* q_ = nullptr;
  Qnn_MemHandle_t h_ = nullptr;
};

// One composed graph, its own context, and the model library that produced it.
// The context is per-graph because every append model declares the same graph
// name: composing two row shapes into a single context is rejected by QNN.
struct Graph {
  void* dl = nullptr;
  GraphInfoPtr* list = nullptr;
  uint32_t count = 0;
  GraphInfo* gi = nullptr;
  FreeGraphsFn freeFn = nullptr;
  Qnn_ContextHandle_t ctx = nullptr;
  bool layer = false;
  bool tq4 = false;
  uint32_t kv_heads = 0;
};

constexpr uint32_t kLayerSlotHeads = 8;
constexpr uint64_t kMaxLayerSlotHandles = 65536;
using LayerSlotKey = std::tuple<uint32_t, uint32_t, uint32_t>;  // rows, position, layer

struct LayerSlotOutputs {
  std::vector<std::unique_ptr<MemHandle>> handles;
  std::vector<Qnn_Tensor_t> tensors;
};

struct LayerSlotSchedule {
  TqKvBufferDescriptor buffer{};
  int fd = -1;
  std::map<LayerSlotKey, LayerSlotOutputs> outputs;
  std::vector<std::pair<uint32_t, uint32_t>> schedule;
};

bool same_layer_slot_binding(const TqKvBufferDescriptor& a,
                              const TqKvBufferDescriptor& b) {
  // Compare values, not struct padding; all cached offsets and borrowed
  // pointers must remain bound to the exact descriptor prepared before run.
#define TQ_SAME_SLOT_FIELD(field) a.field == b.field
  return TQ_SAME_SLOT_FIELD(struct_version) && TQ_SAME_SLOT_FIELD(encoding) &&
      TQ_SAME_SLOT_FIELD(semantics) && TQ_SAME_SLOT_FIELD(alignment) &&
      TQ_SAME_SLOT_FIELD(allocation_identity) && TQ_SAME_SLOT_FIELD(allocation_base) &&
      TQ_SAME_SLOT_FIELD(allocation_bytes) && TQ_SAME_SLOT_FIELD(header_metadata) &&
      TQ_SAME_SLOT_FIELD(sequence_metadata) && TQ_SAME_SLOT_FIELD(packed_k_buffer) &&
      TQ_SAME_SLOT_FIELD(packed_v_buffer) && TQ_SAME_SLOT_FIELD(k_metadata) &&
      TQ_SAME_SLOT_FIELD(v_metadata) && TQ_SAME_SLOT_FIELD(sequence_metadata_offset) &&
      TQ_SAME_SLOT_FIELD(packed_k_offset) && TQ_SAME_SLOT_FIELD(packed_v_offset) &&
      TQ_SAME_SLOT_FIELD(k_metadata_offset) && TQ_SAME_SLOT_FIELD(v_metadata_offset) &&
      TQ_SAME_SLOT_FIELD(packed_head_stride) && TQ_SAME_SLOT_FIELD(packed_layer_stride) &&
      TQ_SAME_SLOT_FIELD(metadata_head_stride) && TQ_SAME_SLOT_FIELD(metadata_layer_stride) &&
      TQ_SAME_SLOT_FIELD(packed_token_bytes) && TQ_SAME_SLOT_FIELD(metadata_token_bytes) &&
      TQ_SAME_SLOT_FIELD(num_layers) && TQ_SAME_SLOT_FIELD(num_kv_heads) &&
      TQ_SAME_SLOT_FIELD(head_dim) && TQ_SAME_SLOT_FIELD(max_tokens);
#undef TQ_SAME_SLOT_FIELD
}

std::string layer_graph_key(bool tq4, uint32_t rows) {
  return std::string(tq4 ? "layer:tq4:" : "layer:fp16:") + std::to_string(rows);
}

bool valid_layer_output_signature(const Graph& graph, uint32_t rows,
                                   uint32_t head_dim) {
  const uint32_t output_count = graph.tq4 ? 32u : 16u;
  if (graph.gi == nullptr || graph.gi->outputTensors == nullptr ||
      graph.gi->numOutputTensors != output_count || graph.kv_heads != kLayerSlotHeads)
    return false;
  static const char* plane_names[] = {"packed_k", "packed_v", "norm_k", "norm_v"};
  for (uint32_t index = 0; index < output_count; ++index) {
    const Qnn_Tensor_t& tensor = graph.gi->outputTensors[index];
    const bool norm = index >= 16;
    const uint32_t width = norm ? 1u : graph.tq4 ? head_dim / 2u : head_dim;
    const Qnn_DataType_t dtype = graph.tq4 && !norm
        ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
    const char* name = tensor.version == QNN_TENSOR_VERSION_1
        ? tensor.v1.name : tensor.v2.name;
    if (name == nullptr || std::string(name) !=
            std::string(plane_names[index / kLayerSlotHeads]) + "_h" +
                std::to_string(index % kLayerSlotHeads) ||
        tRank(tensor) != 4 || tDims(tensor) == nullptr || tDataType(tensor) != dtype ||
        tDims(tensor)[0] != 1 || tDims(tensor)[1] != 1 ||
        tDims(tensor)[2] != rows || tDims(tensor)[3] != width)
      return false;
  }
  return true;
}

// Persistent FP32 input buffers + memhandles for one {encoding, rows} shape.
struct InputSet {
  RpcBuf values;
  MemHandle h_values;
  RpcBuf layer_values[2];
  MemHandle h_layer_values[2];
  RpcBuf position;
  MemHandle h_position;
  // TQ4 only: signs_in/signs_out/codebook for K then V.
  RpcBuf transform[6];
  MemHandle h_transform[6];
  bool tq4 = false;
  bool ready = false;

  InputSet() = default;
  InputSet(const InputSet&) = delete;
  InputSet& operator=(const InputSet&) = delete;
  // Explicit, not relying on member declaration order: every handle is
  // deregistered while the context is alive, and only then is its rpcmem freed.
  ~InputSet() {
    h_position.reset();
    for (int i = 0; i < 2; ++i) h_layer_values[i].reset();
    for (int i = 0; i < 6; ++i) h_transform[i].reset();
    h_values.reset();
    position.reset();
    for (int i = 0; i < 2; ++i) layer_values[i].reset();
    for (int i = 0; i < 6; ++i) transform[i].reset();
    values.reset();
  }
};

// Per-KV-allocation QNN session.
struct Session {
  QNN_INTERFACE_VER_TYPE q{};
  // Provider object returned by QnnInterface_getProviders().  It is owned by
  // backendDl and remains live for the whole Session.  The joint Phase-3/4
  // path exposes this pointer together with backend/device so the attention
  // adapter can create its contexts on this already-registered custom-op
  // runtime instead of creating a third HTP backend in the process.
  const QnnInterface_t* provider = nullptr;
  void* backendDl = nullptr;
  Qnn_LogHandle_t log = nullptr;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  Qnn_ContextHandle_t ctx = nullptr;
  std::map<std::string, Graph> graphs;
  std::map<std::string, InputSet> inputs;
  std::unique_ptr<LayerSlotSchedule> layer_slots;
  // Non-owning attention adapters explicitly lease this runtime.  The owner
  // must not destroy or reconfigure the backend while any lease is live.
  uint64_t runtime_borrowers = 0;

  Session() = default;
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Teardown order follows the QAIRT samples and header lifetime rules:
  // deregister memory (context still alive) -> free the client buffers ->
  // free host-side graph metadata -> QnnContext_free (releases graphs/tensors)
  // -> QnnDevice_free (contexts must be gone first) -> QnnBackend_free ->
  // QnnLog_free (nothing owns the logger) -> dlclose the libraries last.
  ~Session() {
    // 1+2. every memhandle is deregistered before its rpcmem is released, and
    //      both happen while the context is still valid (InputSet::~InputSet).
    layer_slots.reset();
    inputs.clear();
    // 3. host-side GraphInfo (plain malloc; the free symbol lives in the model .so).
    for (auto& entry : graphs) {
      Graph& g = entry.second;
      if (g.freeFn != nullptr && g.list != nullptr) g.freeFn(&g.list, g.count);
      g.list = nullptr;
      g.gi = nullptr;
    }
    // 4. contexts: each releases the graph, ops and tensors created in it.
    for (auto& entry : graphs) {
      if (entry.second.ctx != nullptr) q.contextFree(entry.second.ctx, nullptr);
      entry.second.ctx = nullptr;
    }
    if (ctx != nullptr) q.contextFree(ctx, nullptr);
    ctx = nullptr;
    // 5. the model libraries are safe to unload now that no graph survives.
    for (auto& entry : graphs) {
      if (entry.second.dl != nullptr) dlclose(entry.second.dl);
      entry.second.dl = nullptr;
    }
    graphs.clear();
    // 6. device (only if created), backend, logger -- owned sessions only; a
    //    shared-handle session must never free the host's backend or device.
    if (owns_backend) {
      if (device != nullptr && q.deviceFree != nullptr) q.deviceFree(device);
      if (backend != nullptr && q.backendFree != nullptr) q.backendFree(backend);
      if (log != nullptr && q.logFree != nullptr) q.logFree(log);
      // 7. the backend library holds the interface pointers: unload last.
      if (backendDl != nullptr) dlclose(backendDl);
    }
    device = nullptr;
    backend = nullptr;
    log = nullptr;
    backendDl = nullptr;
  }

  bool owns_backend = true;

  bool init(std::string* why) {
    bool diagnostic_logging = false;
    if (!kernel_diagnostic_logging_requested(&diagnostic_logging, why)) return false;
    if (g_cfg.shared_provider != nullptr) {
      if (diagnostic_logging) {
        *why = "kernel diagnostic logging requires an adapter-owned QNN backend";
        return false;
      }
      // Attach to the host's backend/device.  Nothing backend-level is owned:
      // teardown must only free the context/graphs/memhandles created here.
      owns_backend = false;
      provider = g_cfg.shared_provider;
      q = g_cfg.shared_provider->QNN_INTERFACE_VER_NAME;
      backend = g_cfg.shared_backend;
      device = g_cfg.shared_device;
      if (q.contextCreate == nullptr || q.contextFree == nullptr ||
          q.graphFinalize == nullptr || q.graphExecute == nullptr ||
          q.memRegister == nullptr || q.memDeRegister == nullptr ||
          backend == nullptr) {
        *why = "shared QNN interface is missing required entry points";
        return false;
      }
      // The owner must have registered a package containing the append ops
      // before lending this runtime.  Never re-register on a live shared
      // backend: QAIRT 2.48 can dereference stale duplicate-provider metadata
      // instead of returning a clean duplicate error.  Missing ops are caught
      // fail-closed by compose/finalize below.
      const Qnn_ErrorHandle_t rc =
          q.contextCreate(backend, device, nullptr, &ctx);
      if (rc != QNN_SUCCESS) {
        *why = "QnnContext_create (shared backend) failed rc=" +
               std::to_string(static_cast<unsigned long long>(rc));
        return false;
      }
      return true;
    }
    backendDl = dlopen(g_cfg.backend.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (backendDl == nullptr) { *why = "dlopen(QNN backend) failed"; return false; }
    auto getProviders = reinterpret_cast<Qnn_ErrorHandle_t (*)(
        const QnnInterface_t***, uint32_t*)>(
        dlsym(backendDl, "QnnInterface_getProviders"));
    const QnnInterface_t** providers = nullptr;
    uint32_t count = 0;
    if (getProviders == nullptr || getProviders(&providers, &count) != QNN_SUCCESS ||
        count == 0 || providers == nullptr) {
      *why = "QnnInterface_getProviders failed"; return false;
    }
    provider = providers[0];
    q = provider->QNN_INTERFACE_VER_NAME;
    if (q.backendCreate == nullptr || q.backendFree == nullptr ||
        q.contextCreate == nullptr || q.contextFree == nullptr ||
        q.graphFinalize == nullptr || q.graphExecute == nullptr ||
        q.memRegister == nullptr || q.memDeRegister == nullptr ||
        q.backendRegisterOpPackage == nullptr) {
      *why = "QNN interface is missing required entry points"; return false;
    }
    if (diagnostic_logging) {
      if (q.logCreate == nullptr || q.logFree == nullptr) {
        *why = "QNN kernel diagnostic logging APIs are unavailable";
        return false;
      }
      const Qnn_ErrorHandle_t log_error = q.logCreate(
          kernel_diagnostic_log_callback, QNN_LOG_LEVEL_ERROR, &log);
      if (log_error != QNN_SUCCESS || log == nullptr) {
        *why = "QNN kernel diagnostic logCreate failed rc=" +
               std::to_string(static_cast<unsigned long long>(log_error));
        return false;
      }
    } else if (q.logCreate != nullptr) {
      q.logCreate(qnnLogCb, QNN_LOG_LEVEL_ERROR, &log);
    }
    if (q.backendCreate(log, nullptr, &backend) != QNN_SUCCESS) {
      *why = "QnnBackend_create failed"; return false;
    }
    if (q.backendRegisterOpPackage(backend, g_cfg.arm_pkg.c_str(),
                                   g_cfg.provider.c_str(), "CPU") != QNN_SUCCESS) {
      *why = "registerOpPackage(ARM prepare) failed"; return false;
    }
    if (q.backendRegisterOpPackage(backend, g_cfg.v81_pkg.c_str(),
                                   g_cfg.provider.c_str(), "HTP") != QNN_SUCCESS) {
      *why = "registerOpPackage(V81 HTP skel) failed"; return false;
    }
    if (q.deviceCreate != nullptr) q.deviceCreate(log, nullptr, &device);
    const Qnn_ErrorHandle_t context_rc =
        q.contextCreate(backend, device, nullptr, &ctx);
    if (context_rc != QNN_SUCCESS) {
      *why = "QnnContext_create failed rc=" +
             std::to_string(static_cast<unsigned long long>(context_rc));
      return false;
    }
    return true;
  }

  bool reg(Qnn_ContextHandle_t context, int fd, uint64_t total, uint64_t offset,
           const Qnn_Tensor_t& tmpl, MemHandle* out) {
    QnnMemHtp_Descriptor_t htp;
    std::memset(&htp, 0, sizeof(htp));
    htp.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp.size = total;
    htp.sharedBufferConfig.fd = fd;
    htp.sharedBufferConfig.offset = offset;
    Qnn_MemDescriptor_t desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.memShape.numDim = tRank(tmpl);
    desc.memShape.dimSize = tDims(tmpl);
    desc.memShape.shapeConfig = nullptr;
    desc.dataType = tDataType(tmpl);
    desc.memType = QNN_MEM_TYPE_CUSTOM;
    desc.customInfo = &htp;
    Qnn_MemHandle_t handle = nullptr;
    if (q.memRegister(context, &desc, 1, &handle) != QNN_SUCCESS || handle == nullptr) {
      return false;
    }
    out->adopt(&q, handle);
    return true;
  }

  Graph* graph_for(bool tq4, uint32_t rows, uint32_t kv_heads,
                   std::string* why) {
    const bool layer = g_cfg.granularity == TQ_EXECUTION_GRANULARITY_LAYER;
    const std::string key = std::string(layer ? "layer:" : "head:") +
                            (tq4 ? "tq4:" : "fp16:") +
                            std::to_string(rows);
    auto found = graphs.find(key);
    if (found != graphs.end()) return &found->second;
    const std::string& path = layer
        ? (tq4 ? (rows == 1 ? g_cfg.model_layer_tq4_decode
                            : g_cfg.model_layer_tq4_prefill)
               : (rows == 1 ? g_cfg.model_layer_fp16_decode
                            : g_cfg.model_layer_fp16_prefill))
        : (tq4 ? (rows == 1 ? g_cfg.model_tq4_decode
                            : g_cfg.model_tq4_prefill)
               : (rows == 1 ? g_cfg.model_fp16_decode
                            : g_cfg.model_fp16_prefill));
    if (path.empty()) { *why = "no append model configured for this shape"; return nullptr; }
    // Create the map entry first: if this throws, no resource has been acquired
    // yet. Every failure below tears down what it built and erases the entry.
    Graph& g = graphs[key];
    g.layer = layer;
    g.tq4 = tq4;
    g.kv_heads = kv_heads;
    auto abandon = [&](const char* message) -> Graph* {
      if (g.freeFn != nullptr && g.list != nullptr) g.freeFn(&g.list, g.count);
      if (g.ctx != nullptr) q.contextFree(g.ctx, nullptr);
      if (g.dl != nullptr) dlclose(g.dl);
      graphs.erase(key);
      *why = message;
      return nullptr;
    };
    const Qnn_ErrorHandle_t graph_ctx_rc =
        q.contextCreate(backend, device, nullptr, &g.ctx);
    if (graph_ctx_rc != QNN_SUCCESS) {
      g.ctx = nullptr;
      return abandon("QnnContext_create for the append graph failed");
    }
    g.dl = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (g.dl == nullptr) return abandon("dlopen(append model) failed");
    auto compose = reinterpret_cast<ComposeFn>(dlsym(g.dl, "QnnModel_composeGraphs"));
    g.freeFn = reinterpret_cast<FreeGraphsFn>(dlsym(g.dl, "QnnModel_freeGraphsInfo"));
    if (compose == nullptr) return abandon("append model has no QnnModel_composeGraphs");
    if (compose(backend, q, g.ctx, nullptr, 0, &g.list, &g.count, false, qnnLogCb,
                QNN_LOG_LEVEL_ERROR) != 0 || g.count == 0 || g.list == nullptr) {
      g.list = nullptr;
      return abandon("composeGraphs failed for the append model");
    }
    g.gi = g.list[0];
    if (g.gi == nullptr) return abandon("composeGraphs returned no graph");
    const uint32_t expect_in = layer ? (tq4 ? 9u : 3u)
                                     : (tq4 ? 4u : 1u);
    const uint32_t expect_out = layer ? (tq4 ? 32u : 16u)
                                      : (tq4 ? 2u : 1u);
    if (g.gi->numInputTensors != expect_in || g.gi->numOutputTensors != expect_out) {
      return abandon("append model I/O arity does not match the encoding");
    }
    const uint32_t row_dimension = layer ? 1u : 2u;
    if (g.gi->inputTensors == nullptr || tRank(g.gi->inputTensors[0]) != 4 ||
        tDims(g.gi->inputTensors[0]) == nullptr ||
        tDims(g.gi->inputTensors[0])[row_dimension] != rows) {
      return abandon("append model token dimension does not match rows");
    }
    if (layer && tDims(g.gi->inputTensors[0])[2] != kv_heads) {
      return abandon("all-head append model KV-head dimension mismatch");
    }
    if (layer && !valid_layer_output_signature(
                     g, rows, tDims(g.gi->inputTensors[0])[3])) {
      return abandon("all-head append model must expose complete per-head current slots");
    }
    if (q.graphFinalize(g.gi->graph, nullptr, nullptr) != QNN_SUCCESS) {
      return abandon("graphFinalize failed for the append model");
    }
    return &g;
  }

  // Persistent input buffers/handles for one {encoding, rows}.
  InputSet* inputs_for(bool tq4, uint32_t rows, uint32_t kv_heads,
                       uint32_t head_dim,
                       const Graph& g, std::string* why) {
    const std::string key = std::string(g.layer ? "layer:" : "head:") +
                            (tq4 ? "tq4:" : "fp16:") +
                            std::to_string(rows);
    auto found = inputs.find(key);
    if (found != inputs.end() && found->second.ready) return &found->second;
    InputSet& set = inputs[key];
    set.tq4 = tq4;
    const uint64_t value_bytes = static_cast<uint64_t>(rows) *
                                 (g.layer ? kv_heads : 1u) * head_dim *
                                 sizeof(float);
    if (g.layer) {
      for (uint32_t index = 0; index < 2; ++index) {
        if (!set.layer_values[index].alloc(value_bytes) ||
            set.layer_values[index].fd() < 0 ||
            !reg(g.ctx, set.layer_values[index].fd(), value_bytes, 0,
                 g.gi->inputTensors[index], &set.h_layer_values[index])) {
          *why = "layer graph input allocation/registration failed";
          return nullptr;
        }
        ++g_counters.persistent_mem_registrations;
      }
      const uint32_t position_index = tq4 ? 8u : 2u;
      if (!set.position.alloc(sizeof(int32_t)) || set.position.fd() < 0 ||
          !reg(g.ctx, set.position.fd(), sizeof(int32_t), 0,
               g.gi->inputTensors[position_index], &set.h_position)) {
        *why = "layer graph position allocation/registration failed";
        return nullptr;
      }
      ++g_counters.persistent_mem_registrations;
    } else {
      if (!set.values.alloc(value_bytes)) { *why = "rpcmem alloc(values) failed"; return nullptr; }
      const int vfd = set.values.fd();
      if (vfd < 0) { *why = "rpcmem_to_fd(values) failed"; return nullptr; }
      if (!reg(g.ctx, vfd, value_bytes, 0, g.gi->inputTensors[0], &set.h_values)) {
        *why = "memRegister(values) failed"; return nullptr;
      }
      ++g_counters.persistent_mem_registrations;
    }
    if (tq4) {
      // 0,1,2 = K signs_in/signs_out/codebook ; 3,4,5 = V
      const uint64_t sizes[6] = {head_dim * sizeof(float), head_dim * sizeof(float),
                                 16 * sizeof(float), head_dim * sizeof(float),
                                 head_dim * sizeof(float), 16 * sizeof(float)};
      const uint32_t head_tensor_index[6] = {1, 2, 3, 1, 2, 3};
      for (int i = 0; i < 6; ++i) {
        if (!set.transform[i].alloc(sizes[i])) { *why = "rpcmem alloc(transform) failed"; return nullptr; }
        const int fd = set.transform[i].fd();
        if (fd < 0) { *why = "rpcmem_to_fd(transform) failed"; return nullptr; }
        const uint32_t tensor_index = g.layer
            ? 2u + static_cast<uint32_t>(i)
            : head_tensor_index[i];
        if (!reg(g.ctx, fd, sizes[i], 0, g.gi->inputTensors[tensor_index],
                 &set.h_transform[i])) {
          *why = "memRegister(transform) failed"; return nullptr;
        }
        ++g_counters.persistent_mem_registrations;
      }
    }
    set.ready = true;
    return &set;
  }
};

std::map<uint64_t, std::unique_ptr<Session>> g_sessions;
bool g_shutdown_pending = false;

bool has_active_runtime_borrowers() {
  for (const auto& entry : g_sessions) {
    if (entry.second != nullptr && entry.second->runtime_borrowers != 0) {
      return true;
    }
  }
  return false;
}

// Call only when no borrowed runtime is live.  Session destruction must occur
// before libcdsprpc is unloaded because its persistent input buffers use
// rpcmem_free during teardown.
void teardown_append_runtime() {
  g_cfg.set = false;
  g_cfg.shared_provider = nullptr;
  g_cfg.shared_backend = nullptr;
  g_cfg.shared_device = nullptr;
  g_sessions.clear();
  g_cfg = Config{};
  g_shutdown_pending = false;
  if (g_rpc != nullptr) {
    dlclose(g_rpc);
    g_rpc = nullptr;
    g_alloc = nullptr;
    g_free = nullptr;
    g_tofd = nullptr;
  }
}

void set_error(const TqKvAppendInvocation* inv, const char* message) {
  if (inv == nullptr || inv->error_message == nullptr || inv->error_message_bytes == 0) return;
  const uint64_t capacity = inv->error_message_bytes;
  const size_t limit = static_cast<size_t>(
      capacity > 1 ? (capacity - 1 > 4095 ? 4095 : capacity - 1) : 0);
  const size_t length = std::strlen(message);
  const size_t copied = length < limit ? length : limit;
  std::memcpy(inv->error_message, message, copied);
  inv->error_message[copied] = '\0';
}

uint32_t reject(const TqKvAppendInvocation* inv, const char* message) {
  ++g_counters.rejected_calls;
  std::string text = "tq_kv_append_htp: ";
  text += message;
  set_error(inv, text.c_str());
  return TQ_STATUS_EXECUTION_ERROR;
}

}  // namespace

// -----------------------------------------------------------------------------
extern "C" uint32_t tq_kv_append_htp_configure(
    const char* backend, const char* arm_pkg, const char* v81_pkg,
    const char* fp16_decode, const char* fp16_prefill, const char* tq4_decode,
    const char* tq4_prefill) {
  try {
    if (backend == nullptr || arm_pkg == nullptr || v81_pkg == nullptr ||
        backend[0] == '\0' || arm_pkg[0] == '\0' || v81_pkg[0] == '\0') {
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    // A shared attention adapter may still own contexts and memhandles on this
    // backend.  Refuse reconfiguration rather than invalidating its handles.
    if (has_active_runtime_borrowers() || g_shutdown_pending) {
      return TQ_STATUS_EXECUTION_ERROR;
    }
    // Re-configuring invalidates every session built from the previous paths.
    g_sessions.clear();
    g_cfg.shared_provider = nullptr;
    g_cfg.shared_backend = nullptr;
    g_cfg.shared_device = nullptr;
    g_cfg.backend = backend;
    g_cfg.arm_pkg = arm_pkg;
    g_cfg.v81_pkg = v81_pkg;
    g_cfg.model_fp16_decode = fp16_decode != nullptr ? fp16_decode : "";
    g_cfg.model_fp16_prefill = fp16_prefill != nullptr ? fp16_prefill : "";
    g_cfg.model_tq4_decode = tq4_decode != nullptr ? tq4_decode : "";
    g_cfg.model_tq4_prefill = tq4_prefill != nullptr ? tq4_prefill : "";
    g_cfg.set = true;
    g_shutdown_pending = false;
    return TQ_STATUS_OK;
  } catch (...) {
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Shared-handle configuration: the host process passes its own QNN provider
// interface plus live backend/device handles; the adapter builds only its
// context/graphs/memhandles on them.  qnn_provider must be the QnnInterface_t
// the backend library returned to the host.
extern "C" uint32_t tq_kv_append_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    const char* arm_pkg, const char* v81_pkg, const char* fp16_decode,
    const char* fp16_prefill, const char* tq4_decode, const char* tq4_prefill) {
  try {
    if (qnn_provider == nullptr || backend_handle == nullptr ||
        arm_pkg == nullptr || v81_pkg == nullptr || arm_pkg[0] == '\0' ||
        v81_pkg[0] == '\0') {
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (has_active_runtime_borrowers() || g_shutdown_pending) {
      return TQ_STATUS_EXECUTION_ERROR;
    }
    g_sessions.clear();
    g_cfg.backend.clear();
    g_cfg.arm_pkg = arm_pkg;
    g_cfg.v81_pkg = v81_pkg;
    g_cfg.model_fp16_decode = fp16_decode != nullptr ? fp16_decode : "";
    g_cfg.model_fp16_prefill = fp16_prefill != nullptr ? fp16_prefill : "";
    g_cfg.model_tq4_decode = tq4_decode != nullptr ? tq4_decode : "";
    g_cfg.model_tq4_prefill = tq4_prefill != nullptr ? tq4_prefill : "";
    g_cfg.shared_provider = static_cast<const QnnInterface_t*>(qnn_provider);
    g_cfg.shared_backend = static_cast<Qnn_BackendHandle_t>(backend_handle);
    g_cfg.shared_device = static_cast<Qnn_DeviceHandle_t>(device_handle);
    g_cfg.set = true;
    g_shutdown_pending = false;
    return TQ_STATUS_OK;
  } catch (...) {
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_kv_append_htp_configure_layer_models(
    const char* fp16_decode, const char* fp16_prefill,
    const char* tq4_decode, const char* tq4_prefill) {
  try {
    if (!g_cfg.set || !g_sessions.empty() || fp16_decode == nullptr ||
        fp16_prefill == nullptr || tq4_decode == nullptr ||
        tq4_prefill == nullptr) {
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    g_cfg.model_layer_fp16_decode = fp16_decode;
    g_cfg.model_layer_fp16_prefill = fp16_prefill;
    g_cfg.model_layer_tq4_decode = tq4_decode;
    g_cfg.model_layer_tq4_prefill = tq4_prefill;
    return TQ_STATUS_OK;
  } catch (...) {
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_kv_append_htp_set_granularity(uint32_t granularity) {
  try {
    if ((granularity != TQ_EXECUTION_GRANULARITY_HEAD &&
         granularity != TQ_EXECUTION_GRANULARITY_LAYER) ||
        !g_sessions.empty()) {
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    g_cfg.granularity = granularity;
    return TQ_STATUS_OK;
  } catch (...) {
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Build the session, graph and persistent input buffers up front, before the
// host runs any graph on its own backend. The two-backend probe
// (device/tq_two_backend_probe.cpp) shows a second backend created BEFORE any
// execute coexists with eight resident Phase-2 contexts; creating it lazily at
// the first append -- after linear graphs have already executed -- is what
// failed with QnnContext_create.
extern "C" uint32_t tq_kv_append_htp_prepare(uint64_t allocation_identity,
                                             uint32_t encoding, uint32_t rows,
                                             uint32_t head_dim,
                                             char* error_message,
                                             uint64_t error_message_bytes) {
  auto report = [&](const char* message) {
    if (error_message != nullptr && error_message_bytes > 0) {
      const size_t limit = static_cast<size_t>(error_message_bytes - 1);
      const size_t length = std::strlen(message);
      const size_t copied = length < limit ? length : limit;
      std::memcpy(error_message, message, copied);
      error_message[copied] = '\0';
    }
  };
  try {
    if (!g_cfg.set) { report("adapter is not configured"); return TQ_STATUS_INVALID_ARGUMENT; }
    if (g_cfg.granularity == TQ_EXECUTION_GRANULARITY_LAYER) {
      report("layer granularity requires tq_kv_append_htp_prepare_layer");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (rows == 0 || head_dim == 0) { report("bad prepare geometry"); return TQ_STATUS_INVALID_ARGUMENT; }
    const bool tq4 = (encoding == TQ_KV_ENCODING_TURBOQUANT4);
    if (!tq4 && encoding != TQ_KV_ENCODING_FLOAT16) {
      report("unsupported KV encoding");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    auto found = g_sessions.find(allocation_identity);
    if (found == g_sessions.end()) {
      auto created = std::unique_ptr<Session>(new Session());
      std::string why = "session init failed";
      if (!created->init(&why)) { report(why.c_str()); return TQ_STATUS_EXECUTION_ERROR; }
      found = g_sessions.emplace(allocation_identity, std::move(created)).first;
      ++g_counters.sessions_created;
    }
    Session& session = *found->second;
    std::string why = "graph unavailable";
    Graph* graph = session.graph_for(tq4, rows, 1, &why);
    if (graph == nullptr) { report(why.c_str()); return TQ_STATUS_EXECUTION_ERROR; }
    if (session.inputs_for(tq4, rows, 1, head_dim, *graph, &why) == nullptr) {
      report(why.c_str());
      return TQ_STATUS_EXECUTION_ERROR;
    }
    return TQ_STATUS_OK;
  } catch (...) {
    report("unknown HTP KV append prepare failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_kv_append_htp_prepare_layer(
    uint64_t allocation_identity, uint32_t encoding, uint32_t rows,
    uint32_t kv_heads, uint32_t head_dim, char* error_message,
    uint64_t error_message_bytes) {
  auto report = [&](const char* message) {
    if (error_message != nullptr && error_message_bytes > 0) {
      const size_t limit = static_cast<size_t>(error_message_bytes - 1);
      const size_t length = std::strlen(message);
      const size_t copied = length < limit ? length : limit;
      std::memcpy(error_message, message, copied);
      error_message[copied] = '\0';
    }
  };
  try {
    if (!g_cfg.set ||
        g_cfg.granularity != TQ_EXECUTION_GRANULARITY_LAYER) {
      report("layer append adapter is not configured");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (rows == 0 || rows > 128 || kv_heads != kLayerSlotHeads || head_dim == 0) {
      report("bad layer prepare geometry");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    const bool tq4 = encoding == TQ_KV_ENCODING_TURBOQUANT4;
    if (!tq4 && encoding != TQ_KV_ENCODING_FLOAT16) {
      report("unsupported KV encoding");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    auto found = g_sessions.find(allocation_identity);
    if (found == g_sessions.end()) {
      auto created = std::unique_ptr<Session>(new Session());
      std::string why = "session init failed";
      if (!created->init(&why)) {
        report(why.c_str());
        return TQ_STATUS_EXECUTION_ERROR;
      }
      found = g_sessions.emplace(allocation_identity, std::move(created)).first;
      ++g_counters.sessions_created;
    }
    Session& session = *found->second;
    std::string why = "layer graph unavailable";
    Graph* graph = session.graph_for(tq4, rows, kv_heads, &why);
    if (graph == nullptr ||
        session.inputs_for(tq4, rows, kv_heads, head_dim, *graph, &why) ==
            nullptr) {
      report(why.c_str());
      return TQ_STATUS_EXECUTION_ERROR;
    }
    return TQ_STATUS_OK;
  } catch (...) {
    report("unknown HTP layer KV append prepare failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_kv_append_htp_prepare_layer_slots(
    const TqKvBufferDescriptor* buffer, const uint32_t* row_shapes,
    const uint32_t* positions, uint32_t schedule_count,
    char* error_message, uint64_t error_message_bytes) {
  return tq_kv_append_htp_prepare_layer_slots_budgeted(buffer, row_shapes, positions,
      schedule_count, kMaxLayerSlotHandles, error_message, error_message_bytes);
}

extern "C" uint32_t tq_kv_append_htp_prepare_layer_slots_budgeted(
    const TqKvBufferDescriptor* buffer, const uint32_t* row_shapes,
    const uint32_t* positions, uint32_t schedule_count, uint64_t handle_budget,
    char* error_message, uint64_t error_message_bytes) {
  auto report = [&](const char* message) {
    if (error_message != nullptr && error_message_bytes != 0) {
      const size_t available = static_cast<size_t>(error_message_bytes - 1);
      const size_t length = std::strlen(message);
      const size_t copied = length < available ? length : available;
      std::memcpy(error_message, message, copied);
      error_message[copied] = '\0';
    }
  };
  report("");
  try {
    if (!g_cfg.set || g_cfg.granularity != TQ_EXECUTION_GRANULARITY_LAYER ||
        buffer == nullptr || row_shapes == nullptr || positions == nullptr ||
        schedule_count == 0) {
      report("layer append slot prepare requires a configured explicit schedule");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    TqKvLayoutDescriptor layout{};
    layout.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
    layout.struct_bytes = sizeof(layout);
    const uint32_t validation = tq_kv_layout_describe(
        buffer, &layout, error_message, error_message_bytes);
    if (validation != TQ_STATUS_OK) return validation;
    const auto& b = *buffer;
    if (b.num_kv_heads != kLayerSlotHeads || b.num_layers == 0) {
      report("layer append slot prepare requires eight KV heads");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    const bool tq4 = b.encoding == TQ_KV_ENCODING_TURBOQUANT4;
    const uint32_t outputs_per_layer = tq4 ? 32u : 16u;
    const uint64_t handles_per_step =
        static_cast<uint64_t>(b.num_layers) * outputs_per_layer;
    if (handle_budget == 0 || handle_budget > 262144 || handles_per_step > handle_budget ||
        schedule_count > handle_budget / handles_per_step) {
      report("layer append slot schedule exceeds the explicit handle budget");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    std::vector<std::pair<uint32_t, uint32_t>> schedule;
    schedule.reserve(schedule_count);
    uint64_t expected_position = 0;
    for (uint32_t index = 0; index < schedule_count; ++index) {
      const uint32_t rows = row_shapes[index];
      const uint32_t position = positions[index];
      if (rows == 0 || rows > 128 || position != expected_position ||
          position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
          position > b.max_tokens || rows > b.max_tokens - position) {
        report("layer append slot schedule is not contiguous or exceeds capacity");
        return TQ_STATUS_INVALID_ARGUMENT;
      }
      expected_position += rows;
      schedule.emplace_back(rows, position);
    }
    const auto found = g_sessions.find(b.allocation_identity);
    if (found == g_sessions.end() || found->second == nullptr) {
      report("layer append row shapes must be prepared before output slots");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    Session& session = *found->second;
    if (!ensure_rpc()) {
      report("rpcmem unavailable during layer append slot prepare");
      return TQ_STATUS_EXECUTION_ERROR;
    }
    const int fd = g_tofd(b.allocation_base);
    if (fd < 0) {
      report("layer append slots require the original rpcmem allocation");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (session.layer_slots != nullptr) {
      if (!same_layer_slot_binding(session.layer_slots->buffer, b) ||
          session.layer_slots->fd != fd || session.layer_slots->schedule != schedule) {
        report("cannot replace a prepared layer append slot schedule or allocation");
        return TQ_STATUS_INVALID_ARGUMENT;
      }
      return TQ_STATUS_OK;
    }
    // Check every graph signature before registering the first output. This
    // entry point never creates graphs or new input buffers implicitly.
    for (const auto& item : schedule) {
      const std::string key = layer_graph_key(tq4, item.first);
      const auto graph = session.graphs.find(key);
      const auto input = session.inputs.find(key);
      if (graph == session.graphs.end() || input == session.inputs.end() ||
          !input->second.ready ||
          !valid_layer_output_signature(graph->second, item.first, b.head_dim)) {
        report("layer append slot schedule references an unprepared or incompatible row graph");
        return TQ_STATUS_INVALID_ARGUMENT;
      }
    }
    auto prepared = std::unique_ptr<LayerSlotSchedule>(new LayerSlotSchedule());
    prepared->buffer = b;
    prepared->fd = fd;
    prepared->schedule = schedule;
    for (const auto& item : schedule) {
      const uint32_t rows = item.first;
      const uint32_t position = item.second;
      const Graph& graph = session.graphs.at(layer_graph_key(tq4, rows));
      for (uint32_t layer = 0; layer < b.num_layers; ++layer) {
        auto& output = prepared->outputs[LayerSlotKey{rows, position, layer}];
        output.tensors.assign(graph.gi->outputTensors,
                              graph.gi->outputTensors + outputs_per_layer);
        output.handles.reserve(outputs_per_layer);
        std::vector<tqmem::Item> batch;
        batch.reserve(outputs_per_layer);
        for (uint32_t index = 0; index < outputs_per_layer; ++index) {
          const uint32_t plane = index / kLayerSlotHeads;
          const uint32_t head = index % kLayerSlotHeads;
          const bool norm = plane >= 2;
          const uint64_t base = plane == 0 ? b.packed_k_offset :
              plane == 1 ? b.packed_v_offset :
              plane == 2 ? b.k_metadata_offset : b.v_metadata_offset;
          const uint64_t layer_stride = norm ? b.metadata_layer_stride : b.packed_layer_stride;
          const uint64_t head_stride = norm ? b.metadata_head_stride : b.packed_head_stride;
          const uint32_t token_bytes = norm ? b.metadata_token_bytes : b.packed_token_bytes;
          // The validated layout and schedule bound each multiplication and
          // addition below to the allocation; no descriptor pointer arithmetic
          // or registration can escape the original slot.
          const uint64_t offset = base + static_cast<uint64_t>(layer) * layer_stride +
              static_cast<uint64_t>(head) * head_stride +
              static_cast<uint64_t>(position) * token_bytes;
          const uint64_t bytes = static_cast<uint64_t>(rows) * token_bytes;
          if (offset > b.allocation_bytes || bytes > b.allocation_bytes - offset) {
            report("layer append current output slot exceeds its allocation");
            return TQ_STATUS_INVALID_ARGUMENT;
          }
          auto handle = std::unique_ptr<MemHandle>(new MemHandle());
          if (tqmem::batched) {
            const auto& tensor = output.tensors[index];
            batch.push_back({fd, b.allocation_bytes, offset, tRank(tensor), tDims(tensor), tDataType(tensor)});
          } else if (!session.reg(graph.ctx, fd, b.allocation_bytes, offset,
                           output.tensors[index], handle.get())) {
            report("memRegister(layer append current slot) failed");
            return TQ_STATUS_EXECUTION_ERROR;
          }
          tSetMem(output.tensors[index], handle->get());
          output.handles.push_back(std::move(handle));
        }
        if (tqmem::batched) {
          const auto handles = tqmem::register_batch(session.q, graph.ctx, batch);
          for (uint32_t index = 0; index < outputs_per_layer; ++index) {
            output.handles[index]->adopt(&session.q, handles[index]);
            tSetMem(output.tensors[index], handles[index]);
          }
        }
      }
    }
    session.layer_slots = std::move(prepared);
    g_counters.persistent_mem_registrations +=
        handles_per_step * static_cast<uint64_t>(schedule_count);
    return TQ_STATUS_OK;
  } catch (...) {
    report("unknown HTP layer append slot prepare failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Borrow the live custom-op runtime owned by the prepared append Session.
// A successful call acquires one explicit lease.  The caller must release it
// with tq_kv_append_htp_release_runtime() after destroying every context and
// memhandle it created.  Shutdown is deferred and reconfiguration is rejected
// while any lease is live, so misuse cannot turn these pointers into dangling
// QNN handles.
extern "C" uint32_t tq_kv_append_htp_borrow_runtime(
    uint64_t allocation_identity, const void** qnn_provider,
    void** backend_handle, void** device_handle, char* error_message,
    uint64_t error_message_bytes) {
  auto report = [&](const char* message) {
    if (error_message != nullptr && error_message_bytes > 0) {
      const size_t limit = static_cast<size_t>(error_message_bytes - 1);
      const size_t length = std::strlen(message);
      const size_t copied = length < limit ? length : limit;
      std::memcpy(error_message, message, copied);
      error_message[copied] = '\0';
    }
  };
  try {
    if (qnn_provider == nullptr || backend_handle == nullptr ||
        device_handle == nullptr) {
      report("borrow-runtime output pointer is null");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    *qnn_provider = nullptr;
    *backend_handle = nullptr;
    *device_handle = nullptr;
    if (!g_cfg.set || g_shutdown_pending) {
      report("append runtime is shutting down or not configured");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    const auto found = g_sessions.find(allocation_identity);
    if (found == g_sessions.end() || found->second == nullptr) {
      report("append session was not prepared");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    Session& session = *found->second;
    if (!session.owns_backend || session.provider == nullptr ||
        session.backend == nullptr) {
      report("prepared append session has no live QNN runtime");
      return TQ_STATUS_EXECUTION_ERROR;
    }
    if (session.runtime_borrowers ==
        std::numeric_limits<uint64_t>::max()) {
      report("append runtime lease count overflow");
      return TQ_STATUS_EXECUTION_ERROR;
    }
    ++session.runtime_borrowers;
    *qnn_provider = session.provider;
    *backend_handle = session.backend;
    *device_handle = session.device;
    report("");
    return TQ_STATUS_OK;
  } catch (...) {
    report("unknown append runtime borrow failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Release one lease previously acquired by tq_kv_append_htp_borrow_runtime().
// backend_handle identifies the unique owned Session runtime.  A bad or double
// release fails closed and never tears down an unrelated backend.
extern "C" uint32_t tq_kv_append_htp_release_runtime(
    void* backend_handle, char* error_message, uint64_t error_message_bytes) {
  auto report = [&](const char* message) {
    if (error_message != nullptr && error_message_bytes > 0) {
      const size_t limit = static_cast<size_t>(error_message_bytes - 1);
      const size_t length = std::strlen(message);
      const size_t copied = length < limit ? length : limit;
      std::memcpy(error_message, message, copied);
      error_message[copied] = '\0';
    }
  };
  try {
    if (backend_handle == nullptr) {
      report("release-runtime backend handle is null");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    Session* matched = nullptr;
    for (auto& entry : g_sessions) {
      if (entry.second != nullptr &&
          entry.second->backend ==
              static_cast<Qnn_BackendHandle_t>(backend_handle)) {
        matched = entry.second.get();
        break;
      }
    }
    if (matched == nullptr || matched->runtime_borrowers == 0) {
      report("append runtime lease is not active");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    --matched->runtime_borrowers;
    const bool finish_deferred_shutdown =
        g_shutdown_pending && !has_active_runtime_borrowers();
    report("");
    if (finish_deferred_shutdown) teardown_append_runtime();
    return TQ_STATUS_OK;
  } catch (...) {
    report("unknown append runtime release failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" void tq_kv_append_htp_counters(
    uint64_t* calls, uint64_t* executes, uint64_t* input_copies,
    uint64_t* input_copy_bytes, uint64_t* kv_output_staging,
    uint64_t* persistent_regs, uint64_t* transient_regs, uint64_t* rejected) {
  if (calls != nullptr) *calls = g_counters.htp_append_calls;
  if (executes != nullptr) *executes = g_counters.graph_executes;
  if (input_copies != nullptr) *input_copies = g_counters.input_copies;
  if (input_copy_bytes != nullptr) *input_copy_bytes = g_counters.input_copy_bytes;
  if (kv_output_staging != nullptr) *kv_output_staging = g_counters.kv_output_staging_copies;
  if (persistent_regs != nullptr) *persistent_regs = g_counters.persistent_mem_registrations;
  if (transient_regs != nullptr) *transient_regs = g_counters.transient_mem_registrations;
  if (rejected != nullptr) *rejected = g_counters.rejected_calls;
}

// Session-reuse evidence: how many QNN sessions this process created.  A
// full-model run over one KV allocation must report exactly 1 -- the session,
// its context and its graphs are reused across every append.
extern "C" void tq_kv_append_htp_sessions(uint64_t* sessions_created) {
  if (sessions_created != nullptr) *sessions_created = g_counters.sessions_created;
}

extern "C" void tq_kv_append_htp_timings(uint64_t* execute_ns, uint64_t* input_copy_ns,
                                         uint64_t* append_total_ns) {
  if (execute_ns != nullptr) *execute_ns = g_counters.execute_ns;
  if (input_copy_ns != nullptr) *input_copy_ns = g_counters.input_copy_ns;
  if (append_total_ns != nullptr) *append_total_ns = g_counters.append_total_ns;
}

extern "C" void tq_kv_append_htp_reset_counters(void) { g_counters = Counters{}; }

extern "C" void tq_kv_append_htp_shutdown(void) {
  try {
    // Stop new append/borrow calls immediately, but preserve the QNN owner
    // until every attention borrower has destroyed its contexts/memhandles and
    // explicitly released its lease.
    g_cfg.set = false;
    if (has_active_runtime_borrowers()) {
      g_shutdown_pending = true;
      return;
    }
    teardown_append_runtime();
  } catch (...) {
    // never propagate out of shutdown
  }
}

extern "C" uint32_t tq_kv_append_htp(const TqKvAppendInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  const PerfClock::time_point append_started = PerfClock::now();
  try {
    // ---- 1. exactly the CPU contract (also null-checks/validates transforms) ----
    const uint32_t validation = tq_kv_append_validate(invocation);
    if (validation != TQ_STATUS_OK) {
      ++g_counters.rejected_calls;
      return validation;   // error_message already filled by the shared validator
    }
    const TqKvAppendInvocation& inv = *invocation;
    const TqKvBufferDescriptor& b = *inv.kv_buffer;

    // ---- 2. adapter preconditions ----
    if (!g_cfg.set) return reject(invocation, "adapter is not configured");
    if (b.struct_version != TQ_CUSTOM_OP_API_VERSION)
      return reject(invocation, "unexpected KV descriptor struct_version");
    if (b.semantics != TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED)
      return reject(invocation, "unexpected KV semantics (expected CURRENT_PACKED)");
    const bool tq4 = (b.encoding == TQ_KV_ENCODING_TURBOQUANT4);
    if (!tq4 && b.encoding != TQ_KV_ENCODING_FLOAT16)
      return reject(invocation, "unsupported KV encoding for the HTP backend");
    if (b.allocation_base == nullptr)
      return reject(invocation, "KV descriptor has no allocation base");
    if (g_cfg.granularity == TQ_EXECUTION_GRANULARITY_LAYER &&
        inv.position > static_cast<uint32_t>(
                           std::numeric_limits<int32_t>::max())) {
      return reject(invocation, "append position exceeds int32 graph ABI");
    }

    // ---- 3. finiteness: fail closed BEFORE any device write ----
    const uint64_t elements =
        static_cast<uint64_t>(inv.rows) * inv.kv_heads * inv.head_dim;
    for (uint64_t i = 0; i < elements; ++i) {
      if (!std::isfinite(inv.k_new.data[i]) || !std::isfinite(inv.v_new.data[i])) {
        return reject(invocation, "non-finite KV input");
      }
    }
    // Transform pointers/counts/codebook order were validated above for TQ4.
    if (tq4) {
      for (uint32_t i = 0; i < inv.head_dim; ++i) {
        if (!std::isfinite(inv.k_transform.signs_in[i]) ||
            !std::isfinite(inv.k_transform.signs_out[i]) ||
            !std::isfinite(inv.v_transform.signs_in[i]) ||
            !std::isfinite(inv.v_transform.signs_out[i])) {
          return reject(invocation, "non-finite transform signs");
        }
      }
      for (uint32_t j = 0; j < 16; ++j) {
        if (!std::isfinite(inv.k_transform.codebook[j]) ||
            !std::isfinite(inv.v_transform.codebook[j])) {
          return reject(invocation, "non-finite codebook entry");
        }
      }
    }

    // ---- 4. the KV allocation must be rpcmem/ION backed ----
    if (!ensure_rpc()) return reject(invocation, "rpcmem (libcdsprpc.so) unavailable");
    const int kv_fd = g_tofd(b.allocation_base);
    if (kv_fd < 0)
      return reject(invocation, "KV allocation is not an rpcmem/ION buffer");

    // ---- 5. session / graph / persistent inputs ----
    auto session_it = g_sessions.find(b.allocation_identity);
    if (session_it == g_sessions.end()) {
      if (g_cfg.granularity == TQ_EXECUTION_GRANULARITY_LAYER)
        return reject(invocation, "layer append output schedule was not prepared");
      auto created = std::unique_ptr<Session>(new Session());
      std::string why = "session init failed";
      if (!created->init(&why)) return reject(invocation, why.c_str());
      session_it = g_sessions.emplace(b.allocation_identity, std::move(created)).first;
      ++g_counters.sessions_created;
    }
    Session& session = *session_it->second;
    std::string why = "graph unavailable";
    Graph* graph = nullptr;
    InputSet* inputs = nullptr;
    LayerSlotOutputs* current_slot = nullptr;
    if (g_cfg.granularity == TQ_EXECUTION_GRANULARITY_LAYER) {
      if (session.layer_slots == nullptr || session.layer_slots->fd != kv_fd ||
          !same_layer_slot_binding(session.layer_slots->buffer, b)) {
        return reject(invocation, "layer append allocation differs from prepared slot bindings");
      }
      const auto slot = session.layer_slots->outputs.find(
          LayerSlotKey{inv.rows, inv.position, inv.layer});
      const std::string key = layer_graph_key(tq4, inv.rows);
      const auto prepared_graph = session.graphs.find(key);
      const auto prepared_inputs = session.inputs.find(key);
      if (slot == session.layer_slots->outputs.end() ||
          prepared_graph == session.graphs.end() ||
          prepared_inputs == session.inputs.end() || !prepared_inputs->second.ready) {
        return reject(invocation, "layer append position/row shape is outside its prepared schedule");
      }
      graph = &prepared_graph->second;
      inputs = &prepared_inputs->second;
      current_slot = &slot->second;
    } else {
      graph = session.graph_for(tq4, inv.rows, inv.kv_heads, &why);
      if (graph == nullptr) return reject(invocation, why.c_str());
      inputs = session.inputs_for(tq4, inv.rows, inv.kv_heads,
                                   inv.head_dim, *graph, &why);
    }
    if (inputs == nullptr) return reject(invocation, why.c_str());

    // ---- 6. stage this layer's transforms into the persistent input buffers ----
    if (tq4) {
      const float* sources[6] = {
          inv.k_transform.signs_in, inv.k_transform.signs_out, inv.k_transform.codebook,
          inv.v_transform.signs_in, inv.v_transform.signs_out, inv.v_transform.codebook};
      const PerfClock::time_point copy_started = PerfClock::now();
      for (int i = 0; i < 6; ++i) {
        const uint64_t bytes = inputs->transform[i].bytes();
        std::memcpy(inputs->transform[i].get(), sources[i], static_cast<size_t>(bytes));
        ++g_counters.input_copies;
        g_counters.input_copy_bytes += bytes;
      }
      g_counters.input_copy_ns += ns_since(copy_started);
    }

    // ---- 7. execute according to the selected dispatch granularity --------
    if (graph->layer) {
      const uint64_t value_bytes =
          static_cast<uint64_t>(inv.rows) * inv.kv_heads * inv.head_dim *
          sizeof(float);
      const float* value_sources[2] = {inv.k_new.data, inv.v_new.data};
      const PerfClock::time_point values_copy_started = PerfClock::now();
      for (uint32_t plane = 0; plane < 2; ++plane) {
        std::memcpy(inputs->layer_values[plane].get(), value_sources[plane],
                    static_cast<size_t>(value_bytes));
        ++g_counters.input_copies;
        g_counters.input_copy_bytes += value_bytes;
      }
      *static_cast<int32_t*>(inputs->position.get()) =
          static_cast<int32_t>(inv.position);
      ++g_counters.input_copies;
      g_counters.input_copy_bytes += sizeof(int32_t);
      g_counters.input_copy_ns += ns_since(values_copy_started);

      std::vector<Qnn_Tensor_t> graph_inputs(
          graph->gi->inputTensors,
          graph->gi->inputTensors + graph->gi->numInputTensors);
      // Prepared tensors point only to the current chunk's final head slots.
      // No output handle is created, changed or registered during append.
      if (current_slot == nullptr)
        return reject(invocation, "layer append has no prepared current output slot");
      auto& graph_outputs = current_slot->tensors;
      tSetMem(graph_inputs[0], inputs->h_layer_values[0].get());
      tSetMem(graph_inputs[1], inputs->h_layer_values[1].get());
      if (tq4) {
        for (uint32_t index = 0; index < 6; ++index) {
          tSetMem(graph_inputs[2u + index],
                  inputs->h_transform[index].get());
        }
      }
      tSetMem(graph_inputs[tq4 ? 8u : 2u], inputs->h_position.get());

      const PerfClock::time_point execute_started = PerfClock::now();
      const Qnn_ErrorHandle_t rc = session.q.graphExecute(
          graph->gi->graph, graph_inputs.data(),
          static_cast<uint32_t>(graph_inputs.size()), graph_outputs.data(),
          static_cast<uint32_t>(graph_outputs.size()), nullptr, nullptr);
      g_counters.execute_ns += ns_since(execute_started);
      if (rc != QNN_SUCCESS) {
        return reject(invocation,
                      "QnnGraph_execute(all-head encode-and-append) failed");
      }
      ++g_counters.graph_executes;
#ifdef TQ_KV_APPEND_FAULT_INJECTION
      if (fail_after_executes() == 1) {
        return reject(
            invocation,
            "injected failure after HTP executes "
            "(TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES; "
            "TQ_KV_APPEND_FAULT_HOOK_ACTIVE)");
      }
#endif
    } else {
    // Head granularity: one execute per (head, K|V); output slot handles are
    // per append.  This is the historical Phase-3 path.
    const uint64_t value_bytes = inputs->values.bytes();
    float* staged = static_cast<float*>(inputs->values.get());
#ifdef TQ_KV_APPEND_FAULT_INJECTION
    // Re-read for each append so a failed invocation can clear the variable and
    // retry on the same live session.
    const int64_t fail_after = fail_after_executes();
    uint32_t execute_count = 0;
#endif
    for (uint32_t head = 0; head < inv.kv_heads; ++head) {
      for (int key = 1; key >= 0; --key) {
        const float* source = (key != 0) ? inv.k_new.data : inv.v_new.data;
        const PerfClock::time_point gather_started = PerfClock::now();
        for (uint32_t row = 0; row < inv.rows; ++row) {
          for (uint32_t channel = 0; channel < inv.head_dim; ++channel) {
            staged[row * inv.head_dim + channel] =
                source[(static_cast<uint64_t>(row) * inv.kv_heads + head) * inv.head_dim +
                       channel];
          }
        }
        g_counters.input_copy_ns += ns_since(gather_started);
        ++g_counters.input_copies;
        g_counters.input_copy_bytes += value_bytes;

        const uint32_t token = inv.position;
        const uint64_t packed_offset =
            (key != 0 ? b.packed_k_offset : b.packed_v_offset) +
            static_cast<uint64_t>(inv.layer) * b.packed_layer_stride +
            static_cast<uint64_t>(head) * b.packed_head_stride +
            static_cast<uint64_t>(token) * b.packed_token_bytes;

        MemHandle packed;   // RAII: deregistered on every exit path below
        if (!session.reg(graph->ctx, kv_fd, b.allocation_bytes, packed_offset,
                         graph->gi->outputTensors[0], &packed)) {
          return reject(invocation, "memRegister(packed KV slot) failed");
        }
        ++g_counters.transient_mem_registrations;

        Qnn_Tensor_t in0 = graph->gi->inputTensors[0];
        Qnn_Tensor_t out0 = graph->gi->outputTensors[0];
        tSetMem(in0, inputs->h_values.get());
        tSetMem(out0, packed.get());

        Qnn_ErrorHandle_t rc = QNN_SUCCESS;
        if (tq4) {
          const uint64_t norm_offset =
              (key != 0 ? b.k_metadata_offset : b.v_metadata_offset) +
              static_cast<uint64_t>(inv.layer) * b.metadata_layer_stride +
              static_cast<uint64_t>(head) * b.metadata_head_stride +
              static_cast<uint64_t>(token) * b.metadata_token_bytes;
          MemHandle norm;
          if (!session.reg(graph->ctx, kv_fd, b.allocation_bytes, norm_offset,
                           graph->gi->outputTensors[1], &norm)) {
            return reject(invocation, "memRegister(norm metadata slot) failed");
          }
          ++g_counters.transient_mem_registrations;
          const int base = (key != 0) ? 0 : 3;
          Qnn_Tensor_t in1 = graph->gi->inputTensors[1];
          Qnn_Tensor_t in2 = graph->gi->inputTensors[2];
          Qnn_Tensor_t in3 = graph->gi->inputTensors[3];
          Qnn_Tensor_t out1 = graph->gi->outputTensors[1];
          tSetMem(in1, inputs->h_transform[base + 0].get());
          tSetMem(in2, inputs->h_transform[base + 1].get());
          tSetMem(in3, inputs->h_transform[base + 2].get());
          tSetMem(out1, norm.get());
          Qnn_Tensor_t ins[4] = {in0, in1, in2, in3};
          Qnn_Tensor_t outs[2] = {out0, out1};
          // Registration and scoped memhandle destruction are adapter costs,
          // not graphExecute time. Keep the same timer boundary as layer-wise.
          const PerfClock::time_point execute_started = PerfClock::now();
          rc = session.q.graphExecute(graph->gi->graph, ins, 4, outs, 2, nullptr, nullptr);
          g_counters.execute_ns += ns_since(execute_started);
        } else {
          const PerfClock::time_point execute_started = PerfClock::now();
          rc = session.q.graphExecute(graph->gi->graph, &in0, 1, &out0, 1, nullptr, nullptr);
          g_counters.execute_ns += ns_since(execute_started);
        }
        if (rc != QNN_SUCCESS) return reject(invocation, "QnnGraph_execute failed");
        ++g_counters.graph_executes;
#ifdef TQ_KV_APPEND_FAULT_INJECTION
        ++execute_count;
        if (fail_after > 0 && static_cast<int64_t>(execute_count) == fail_after) {
          // Verification path: exactly N HTP executes completed and their
          // target slots remain uncommitted.  The application must not run
          // attention or advance sequence metadata after this non-OK return.
          return reject(
              invocation,
              "injected failure after HTP executes "
              "(TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES; "
              "TQ_KV_APPEND_FAULT_HOOK_ACTIVE)");
        }
#endif
      }
    }
    }

    // ---- 8. payload metrics only; the application commits sequence metadata ----
    *inv.metrics = TqKvAppendMetrics{};
    inv.metrics->logical_append_bytes =
        static_cast<uint64_t>(inv.rows) * inv.kv_heads * 2 *
        (static_cast<uint64_t>(b.packed_token_bytes) + b.metadata_token_bytes);
    ++g_counters.htp_append_calls;
    const uint64_t elapsed = ns_since(append_started);
    g_counters.append_total_ns += elapsed;
    if (inv.collect_performance != 0) inv.metrics->append_ns = elapsed;
    return TQ_STATUS_OK;
  } catch (const std::bad_alloc&) {
    return reject(invocation, "out of memory");
  } catch (const std::exception& error) {
    return reject(invocation, error.what());
  } catch (...) {
    return reject(invocation, "unknown HTP KV append failure");
  }
}
