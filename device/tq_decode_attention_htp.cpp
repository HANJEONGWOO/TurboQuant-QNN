// =============================================================================
// Phase-4 production HTP decode-attention adapter.
//
// One TqDecodeAttentionInvocation describes one decoder layer and every query
// head.  The adapter stages Q (and, for TQ4, the current layer transform), then
// submits exactly one graphExecute.  Complete CURRENT_PACKED K/V planes are
// registered as one persistent memhandle per layer/plane in each fixed-row-shape
// QNN context during prepare.  Execute selects the invocation layer's handles;
// nothing is registered per token/head or inside the decode call.  This keeps
// each graph tensor at [1,H,T,C], avoiding HTP finalize limits for large whole-
// model tensors while still covering every byte of every cache layer.  There is
// no dense K/V materialization and no CPU fallback.  (QNN memhandles are
// context-owned, so M=16 and M=1 contexts cannot share handles.)
//
// The application owns the rpcmem/ION KV allocation.  This file only owns the
// process-local QNN objects and memhandles associated with that allocation.  No
// QNN handle, fd, or adapter pointer is written into the persistent KV header.
//
// This adapter is intentionally single-threaded, matching the production
// decoder loop.  Multi-allocation support is provided by the session registry,
// but concurrent calls require a future synchronization contract.
// =============================================================================
#include "QnnBackend.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnInterface.h"
#include "QnnLog.h"
#include "QnnMem.h"
#include "QnnTensor.h"
#include "QnnTypes.h"
#include "HTP/QnnHtpMem.h"
#include "turboquant_custom_op_api.h"
#include "tq_encode_append_attention_slots.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <string>
#include <vector>

// The implementation lives in runtime/turboquant_full_model.cpp. CPU and HTP attention
// therefore use exactly one descriptor/geometry/mask/transform validator.
extern "C" uint32_t tq_decode_attention_validate(
    const TqDecodeAttentionInvocation* invocation);
extern "C" uint32_t tq_kv_append_validate(
    const TqKvAppendInvocation* invocation);
// Joint mode holds an explicit lease on the append-owned QNN runtime.  The
// append adapter refuses reconfiguration and defers shutdown until this lease
// is released after all attention contexts/memhandles have been destroyed.
extern "C" uint32_t tq_kv_append_htp_release_runtime(
    void* backend_handle, char* error_message,
    uint64_t error_message_bytes) __attribute__((weak));

namespace {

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

constexpr int kRpcHeapSystem = 25;  // RPCMEM_HEAP_ID_SYSTEM
constexpr uint32_t kRpcFlags = 1;   // RPCMEM_DEFAULT_FLAGS
constexpr uint32_t kProfileWords = 9;
constexpr uint32_t kTq4TransformCount = 6;
constexpr uint32_t kCodebookSize = 16;

Qnn_DataType_t tensor_dtype(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.dataType
                                                 : tensor.v2.dataType;
}

uint32_t tensor_rank(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.rank
                                                 : tensor.v2.rank;
}

uint32_t* tensor_dims(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.dimensions
                                                 : tensor.v2.dimensions;
}

void tensor_set_handle(Qnn_Tensor_t* tensor, Qnn_MemHandle_t handle) {
  if (tensor->version == QNN_TENSOR_VERSION_1) {
    tensor->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor->v1.memHandle = handle;
  } else {
    tensor->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor->v2.memHandle = handle;
  }
}

void qnn_log_callback(const char*, QnnLog_Level_t, uint64_t, va_list) {}

bool tensor_shape4(const Qnn_Tensor_t& tensor, uint32_t d0, uint32_t d1,
                   uint32_t d2, uint32_t d3) {
  if (tensor_rank(tensor) != 4 || tensor_dims(tensor) == nullptr) return false;
  const uint32_t* const dims = tensor_dims(tensor);
  return dims[0] == d0 && dims[1] == d1 && dims[2] == d2 && dims[3] == d3;
}

bool tensor_elements(const Qnn_Tensor_t& tensor, uint64_t* elements) {
  if (elements == nullptr || tensor_dims(tensor) == nullptr) return false;
  uint64_t product = 1;
  const uint32_t rank = tensor_rank(tensor);
  for (uint32_t index = 0; index < rank; ++index) {
    const uint32_t dimension = tensor_dims(tensor)[index];
    if (dimension == 0 ||
        product > std::numeric_limits<uint64_t>::max() / dimension) {
      return false;
    }
    product *= dimension;
  }
  *elements = product;
  return true;
}

bool checked_mul(uint64_t left, uint64_t right, uint64_t* result) {
  if (result == nullptr ||
      (right != 0 && left > std::numeric_limits<uint64_t>::max() / right)) {
    return false;
  }
  *result = left * right;
  return true;
}

bool checked_add(uint64_t left, uint64_t right, uint64_t* result) {
  if (result == nullptr ||
      left > std::numeric_limits<uint64_t>::max() - right) {
    return false;
  }
  *result = left + right;
  return true;
}

void write_error_bytes(char* destination, uint64_t capacity,
                       const char* message, size_t message_bytes) noexcept {
  if (destination == nullptr || capacity == 0) return;
  const uint64_t bounded = std::min<uint64_t>(
      capacity, static_cast<uint64_t>(std::numeric_limits<size_t>::max()));
  const size_t bytes = static_cast<size_t>(bounded);
  const size_t copied = std::min(message_bytes, bytes - 1);
  if (copied != 0) std::memcpy(destination, message, copied);
  destination[copied] = '\0';
}

void write_error(char* destination, uint64_t capacity,
                 const char* message) noexcept {
  const char* const safe = message != nullptr ? message : "";
  write_error_bytes(destination, capacity, safe, std::strlen(safe));
}

void write_error(char* destination, uint64_t capacity,
                 const std::string& message) noexcept {
  write_error_bytes(destination, capacity, message.data(), message.size());
}

using PerfClock = std::chrono::steady_clock;

uint64_t elapsed_ns(const PerfClock::time_point& start) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(PerfClock::now() -
                                                           start)
          .count());
}

uint64_t saturating_add(uint64_t left, uint64_t right) {
  if (left > std::numeric_limits<uint64_t>::max() - right) {
    return std::numeric_limits<uint64_t>::max();
  }
  return left + right;
}

struct Config {
  std::string backend;
  std::string arm_package;
  std::string v81_package;
  std::string provider = "exampleInterfaceProvider";
  std::string fp16_r1;
  std::string fp16_prefill;
  std::string tq4_r1;
  std::string tq4_prefill;
  std::string fused_tq4_r1;
  std::string fused_tq4_prefill;
  // Joint HTP append+attention mode borrows the append adapter's already
  // registered custom-op backend/device.  This keeps the process at the two
  // hardware-proven runtimes (linear + custom ops); registering the same
  // provider on a third backend crashes inside QAIRT 2.48 HTP Prepare.
  const QnnInterface_t* shared_provider = nullptr;
  Qnn_BackendHandle_t shared_backend = nullptr;
  Qnn_DeviceHandle_t shared_device = nullptr;
  bool shared_lease_active = false;
  uint32_t granularity = TQ_EXECUTION_GRANULARITY_LAYER;
  bool fused_tq4 = false;
  bool configured = false;
};

Config g_config;

struct Counters {
  uint64_t htp_attention_calls = 0;
  uint64_t graph_executes = 0;
  uint64_t input_copies = 0;
  uint64_t input_copy_bytes = 0;
  uint64_t output_copies = 0;
  uint64_t output_copy_bytes = 0;
  uint64_t persistent_mem_registrations = 0;
  // Re-registrations in the invocation/decode path.  The initial persistent
  // registration occurs once in each fixed-row-shape QNN context.
  uint64_t plane_reregistrations = 0;  // structural invariant: always zero
  uint64_t sessions_created = 0;
  uint64_t rejected_calls = 0;
  uint64_t execute_ns = 0;
  uint64_t input_copy_ns = 0;
  uint64_t output_copy_ns = 0;
  uint64_t transform_copy_ns = 0;
  uint64_t attention_total_ns = 0;
  uint64_t mem_registration_ns = 0;
};

Counters g_counters;
std::array<uint64_t, kProfileWords> g_profile{};

// Verification-only post-execute fault injection.  A successful HTP execute
// may have populated the adapter-owned rpcmem output, but the application
// context, metrics and commit point are still unpublished at this point.  The
// production adapter is compiled without TQ_DECODE_ATTENTION_FAULT_INJECTION,
// so neither the environment lookup nor its identifying string exists in a
// deployed binary.
#ifdef TQ_DECODE_ATTENTION_FAULT_INJECTION
uint64_t g_fault_successful_graph_executes = 0;

int64_t fault_after_successful_executes() {
  const char* const raw =
      std::getenv("TQ_DECODE_ATTENTION_HTP_FAIL_AFTER_EXECUTES");
  if (raw == nullptr || raw[0] == '\0') return -1;
  char* end = nullptr;
  const long long parsed = std::strtoll(raw, &end, 10);
  if (end == nullptr || *end != '\0' || parsed <= 0) return -1;
  return static_cast<int64_t>(parsed);
}
#endif

struct SequenceBucket {
  uint64_t calls = 0;
  uint64_t execute_ns = 0;
  uint64_t total_ns = 0;
  std::array<uint64_t, kProfileWords> profile{};
};

// Indexed directly by sequence_length.  Capacity is allocated during prepare,
// never in the decode path, so profiling evidence cannot introduce a late
// allocation failure after graph execution/context publication.
std::vector<SequenceBucket> g_sequence_buckets;

void* g_rpc_library = nullptr;
RpcAllocFn g_rpc_alloc = nullptr;
RpcFreeFn g_rpc_free = nullptr;
RpcToFdFn g_rpc_to_fd = nullptr;

bool ensure_rpcmem() {
  if (g_rpc_library == nullptr) {
    g_rpc_library = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (g_rpc_library == nullptr) return false;
    g_rpc_alloc =
        reinterpret_cast<RpcAllocFn>(dlsym(g_rpc_library, "rpcmem_alloc"));
    g_rpc_free =
        reinterpret_cast<RpcFreeFn>(dlsym(g_rpc_library, "rpcmem_free"));
    g_rpc_to_fd =
        reinterpret_cast<RpcToFdFn>(dlsym(g_rpc_library, "rpcmem_to_fd"));
  }
  return g_rpc_alloc != nullptr && g_rpc_free != nullptr &&
         g_rpc_to_fd != nullptr;
}

class RpcBuffer {
 public:
  RpcBuffer() = default;
  RpcBuffer(const RpcBuffer&) = delete;
  RpcBuffer& operator=(const RpcBuffer&) = delete;
  ~RpcBuffer() { reset(); }

  bool allocate(uint64_t bytes) {
    reset();
    if (bytes == 0 ||
        bytes > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        !ensure_rpcmem()) {
      return false;
    }
    data_ = g_rpc_alloc(kRpcHeapSystem, kRpcFlags, static_cast<int>(bytes));
    if (data_ == nullptr) return false;
    bytes_ = bytes;
    return true;
  }

  void reset() noexcept {
    if (data_ != nullptr && g_rpc_free != nullptr) g_rpc_free(data_);
    data_ = nullptr;
    bytes_ = 0;
  }

  void* data() const { return data_; }
  uint64_t bytes() const { return bytes_; }
  int fd() const {
    return data_ != nullptr && g_rpc_to_fd != nullptr ? g_rpc_to_fd(data_)
                                                       : -1;
  }

 private:
  void* data_ = nullptr;
  uint64_t bytes_ = 0;
};

class MemHandle {
 public:
  MemHandle() = default;
  MemHandle(const MemHandle&) = delete;
  MemHandle& operator=(const MemHandle&) = delete;
  MemHandle(MemHandle&& other) noexcept
      : interface_(other.interface_), handle_(other.handle_) {
    other.interface_ = nullptr;
    other.handle_ = nullptr;
  }
  MemHandle& operator=(MemHandle&& other) noexcept {
    if (this != &other) {
      reset();
      interface_ = other.interface_;
      handle_ = other.handle_;
      other.interface_ = nullptr;
      other.handle_ = nullptr;
    }
    return *this;
  }
  ~MemHandle() { reset(); }

  void adopt(const QNN_INTERFACE_VER_TYPE* interface,
             Qnn_MemHandle_t handle) {
    reset();
    interface_ = interface;
    handle_ = handle;
  }

  void reset() noexcept {
    if (interface_ != nullptr && handle_ != nullptr) {
      Qnn_MemHandle_t handle = handle_;
      interface_->memDeRegister(&handle, 1);
    }
    interface_ = nullptr;
    handle_ = nullptr;
  }

  Qnn_MemHandle_t get() const { return handle_; }
  bool valid() const { return handle_ != nullptr; }

 private:
  const QNN_INTERFACE_VER_TYPE* interface_ = nullptr;
  Qnn_MemHandle_t handle_ = nullptr;
};

struct Buffers {
  RpcBuffer query;
  RpcBuffer key;
  RpcBuffer value;
  RpcBuffer output;
  RpcBuffer scalars;
  RpcBuffer transforms[kTq4TransformCount];
  RpcBuffer profile;

  MemHandle query_handle;
  MemHandle key_handle;
  MemHandle value_handle;
  // One persistent handle per decoder layer and plane, all registered during
  // prepare in this graph context.  Execute only selects handles; it never
  // registers or deregisters a KV region.
  std::vector<MemHandle> packed_k_layer_handles;
  std::vector<MemHandle> packed_v_layer_handles;
  std::vector<MemHandle> k_metadata_layer_handles;
  std::vector<MemHandle> v_metadata_layer_handles;
  // position -> [layer][K0..7,V0..7,Knorm0..7,Vnorm0..7]. These only cover
  // scheduled current slots, never the old/tail portion of a graph output.
  using CurrentSlotHandles = std::vector<std::array<MemHandle, 32>>;
  std::map<uint32_t, CurrentSlotHandles> current_slots;
  MemHandle scalar_handles[4];
  MemHandle transform_handles[kTq4TransformCount];
  MemHandle output_handle;
  MemHandle profile_handle;

  uint64_t query_bytes = 0;
  uint64_t kv_new_bytes = 0;
  bool tq4 = false;
  bool has_profile = false;
  bool ready = false;

  Buffers() = default;
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;

  void clear() noexcept {
    // Every memhandle is deregistered while its context and backing allocation
    // are still alive.  Plane handles reference the application allocation and
    // therefore do not own/free it.
    profile_handle.reset();
    output_handle.reset();
    for (auto& handle : transform_handles) handle.reset();
    for (auto& handle : scalar_handles) handle.reset();
    current_slots.clear();
    v_metadata_layer_handles.clear();
    k_metadata_layer_handles.clear();
    packed_v_layer_handles.clear();
    packed_k_layer_handles.clear();
    value_handle.reset();
    key_handle.reset();
    query_handle.reset();

    profile.reset();
    for (auto& transform : transforms) transform.reset();
    scalars.reset();
    output.reset();
    value.reset();
    key.reset();
    query.reset();
    query_bytes = 0;
    kv_new_bytes = 0;
    tq4 = false;
    has_profile = false;
    ready = false;
  }

  ~Buffers() { clear(); }
};

struct Graph {
  void* model_library = nullptr;
  GraphInfoPtr* graph_list = nullptr;
  uint32_t graph_count = 0;
  GraphInfo* info = nullptr;
  FreeGraphsFn free_graphs = nullptr;
  Qnn_ContextHandle_t context = nullptr;
  Buffers buffers;
  uint32_t rows = 0;
  bool tq4 = false;
  bool fused = false;

  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
};

struct Session {
  QNN_INTERFACE_VER_TYPE qnn{};
  void* backend_library = nullptr;
  Qnn_LogHandle_t log = nullptr;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  std::map<std::string, std::unique_ptr<Graph>> graphs;

  TqKvBufferDescriptor buffer{};
  TqKvLayoutDescriptor layout{};
  uint32_t query_heads = 0;
  int allocation_fd = -1;
  bool owns_runtime = true;
  bool fused_slots_ready = false;

  Session() = default;
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  ~Session() {
    // 1. persistent memhandles, then adapter-owned rpcmem, while contexts live.
    for (auto& entry : graphs) entry.second->buffers.clear();
    // 2. host graph metadata while each model library remains loaded.
    for (auto& entry : graphs) {
      Graph& graph = *entry.second;
      if (graph.free_graphs != nullptr && graph.graph_list != nullptr) {
        graph.free_graphs(&graph.graph_list, graph.graph_count);
      }
      graph.graph_list = nullptr;
      graph.info = nullptr;
    }
    // 3. QNN graph contexts.
    for (auto& entry : graphs) {
      Graph& graph = *entry.second;
      if (graph.context != nullptr) qnn.contextFree(graph.context, nullptr);
      graph.context = nullptr;
    }
    // 4. model libraries after graph/context teardown.
    for (auto& entry : graphs) {
      Graph& graph = *entry.second;
      if (graph.model_library != nullptr) dlclose(graph.model_library);
      graph.model_library = nullptr;
    }
    graphs.clear();
    // 5. device/backend/log/backend DSO.  A shared session owns only the
    // contexts/graphs/memhandles above; the append adapter outlives and frees
    // the borrowed runtime after attention shutdown.
    if (owns_runtime) {
      if (device != nullptr && qnn.deviceFree != nullptr) qnn.deviceFree(device);
      if (backend != nullptr && qnn.backendFree != nullptr)
        qnn.backendFree(backend);
      if (log != nullptr && qnn.logFree != nullptr) qnn.logFree(log);
      if (backend_library != nullptr) dlclose(backend_library);
    }
    device = nullptr;
    backend = nullptr;
    log = nullptr;
    backend_library = nullptr;
  }

  bool initialize(std::string* error) {
    if (g_config.shared_provider != nullptr) {
      owns_runtime = false;
      qnn = g_config.shared_provider->QNN_INTERFACE_VER_NAME;
      backend = g_config.shared_backend;
      device = g_config.shared_device;
      if (backend == nullptr || qnn.contextCreate == nullptr ||
          qnn.contextFree == nullptr || qnn.graphFinalize == nullptr ||
          qnn.graphExecute == nullptr || qnn.memRegister == nullptr ||
          qnn.memDeRegister == nullptr) {
        *error = "shared append QNN runtime is incomplete";
        return false;
      }
      // The append owner registered the combined ARM package and unified V81
      // skel before creating any custom-op context.  Re-registering here is
      // both unnecessary and unsafe on QAIRT 2.48.
      return true;
    }
    backend_library =
        dlopen(g_config.backend.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (backend_library == nullptr) {
      *error = "dlopen(QNN HTP backend) failed";
      return false;
    }
    auto get_providers = reinterpret_cast<Qnn_ErrorHandle_t (*)(
        const QnnInterface_t***, uint32_t*)>(
        dlsym(backend_library, "QnnInterface_getProviders"));
    const QnnInterface_t** providers = nullptr;
    uint32_t provider_count = 0;
    if (get_providers == nullptr ||
        get_providers(&providers, &provider_count) != QNN_SUCCESS ||
        providers == nullptr || provider_count == 0 || providers[0] == nullptr) {
      *error = "QnnInterface_getProviders failed";
      return false;
    }
    qnn = providers[0]->QNN_INTERFACE_VER_NAME;
    if (qnn.backendCreate == nullptr || qnn.backendFree == nullptr ||
        qnn.backendRegisterOpPackage == nullptr || qnn.contextCreate == nullptr ||
        qnn.contextFree == nullptr || qnn.graphFinalize == nullptr ||
        qnn.graphExecute == nullptr || qnn.memRegister == nullptr ||
        qnn.memDeRegister == nullptr ||
        (qnn.deviceCreate != nullptr && qnn.deviceFree == nullptr) ||
        (qnn.logCreate != nullptr && qnn.logFree == nullptr)) {
      *error = "QNN HTP interface is missing required functions";
      return false;
    }
    if (qnn.logCreate != nullptr) {
      qnn.logCreate(qnn_log_callback, QNN_LOG_LEVEL_ERROR, &log);
    }
    Qnn_ErrorHandle_t status = qnn.backendCreate(log, nullptr, &backend);
    if (status != QNN_SUCCESS) {
      *error = "QnnBackend_create failed rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      return false;
    }
    status = qnn.backendRegisterOpPackage(
        backend, g_config.arm_package.c_str(), g_config.provider.c_str(), "CPU");
    if (status != QNN_SUCCESS) {
      *error = "registerOpPackage(ARM prepare) failed rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      return false;
    }
    status = qnn.backendRegisterOpPackage(
        backend, g_config.v81_package.c_str(), g_config.provider.c_str(), "HTP");
    if (status != QNN_SUCCESS) {
      *error = "registerOpPackage(V81 HTP) failed rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      return false;
    }
    if (qnn.deviceCreate != nullptr) {
      status = qnn.deviceCreate(log, nullptr, &device);
      if (status != QNN_SUCCESS) {
        *error = "QnnDevice_create failed rc=" +
                 std::to_string(static_cast<unsigned long long>(status));
        return false;
      }
    }
    return true;
  }

  bool register_region(Qnn_ContextHandle_t context, int fd, uint64_t total,
                       uint64_t offset, const Qnn_Tensor_t& tensor,
                       MemHandle* destination, std::string* error) {
    QnnMemHtp_Descriptor_t htp{};
    htp.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp.size = total;
    htp.sharedBufferConfig.fd = fd;
    htp.sharedBufferConfig.offset = offset;
    Qnn_MemDescriptor_t descriptor{};
    descriptor.memShape.numDim = tensor_rank(tensor);
    descriptor.memShape.dimSize = tensor_dims(tensor);
    descriptor.memShape.shapeConfig = nullptr;
    descriptor.dataType = tensor_dtype(tensor);
    descriptor.memType = QNN_MEM_TYPE_CUSTOM;
    descriptor.customInfo = &htp;
    Qnn_MemHandle_t handle = nullptr;
    const PerfClock::time_point started = PerfClock::now();
    const Qnn_ErrorHandle_t status =
        qnn.memRegister(context, &descriptor, 1, &handle);
    g_counters.mem_registration_ns = saturating_add(
        g_counters.mem_registration_ns, elapsed_ns(started));
    if (status != QNN_SUCCESS || handle == nullptr) {
      *error = "QnnMem_register failed rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      return false;
    }
    destination->adopt(&qnn, handle);
    ++g_counters.persistent_mem_registrations;
    return true;
  }

  bool descriptor_matches(const TqKvBufferDescriptor& candidate,
                          uint32_t candidate_query_heads) const {
    return candidate.allocation_identity == buffer.allocation_identity &&
           candidate.allocation_base == buffer.allocation_base &&
           candidate.allocation_bytes == buffer.allocation_bytes &&
           candidate.encoding == buffer.encoding &&
           candidate.semantics == buffer.semantics &&
           candidate.num_layers == buffer.num_layers &&
           candidate.num_kv_heads == buffer.num_kv_heads &&
           candidate.head_dim == buffer.head_dim &&
           candidate.max_tokens == buffer.max_tokens &&
           candidate.packed_k_offset == buffer.packed_k_offset &&
           candidate.packed_v_offset == buffer.packed_v_offset &&
           candidate.k_metadata_offset == buffer.k_metadata_offset &&
           candidate.v_metadata_offset == buffer.v_metadata_offset &&
           candidate.packed_token_bytes == buffer.packed_token_bytes &&
           candidate.metadata_token_bytes == buffer.metadata_token_bytes &&
           candidate.packed_head_stride == buffer.packed_head_stride &&
           candidate.packed_layer_stride == buffer.packed_layer_stride &&
           candidate.metadata_head_stride == buffer.metadata_head_stride &&
           candidate.metadata_layer_stride == buffer.metadata_layer_stride &&
           candidate_query_heads == query_heads;
  }

  const std::string& model_path(bool tq4, uint32_t rows, bool fused) const {
    if (fused) {
      return rows == 1 ? g_config.fused_tq4_r1
                       : g_config.fused_tq4_prefill;
    }
    if (tq4) return rows == 1 ? g_config.tq4_r1 : g_config.tq4_prefill;
    return rows == 1 ? g_config.fp16_r1 : g_config.fp16_prefill;
  }

  bool validate_graph_signature(const Graph& graph, std::string* error) const {
    const GraphInfo& info = *graph.info;
    if (graph.fused) {
      if (!graph.tq4 || buffer.num_kv_heads != 8 ||
          info.numInputTensors != 16 || info.numOutputTensors != 33) {
        *error = "fused TQ4 graph I/O arity mismatch";
        return false;
      }
      const uint32_t packed_coordinates = buffer.head_dim / 2;
      if (!tensor_shape4(info.inputTensors[0], 1, graph.rows, query_heads,
                         buffer.head_dim) ||
          !tensor_shape4(info.inputTensors[1], 1, graph.rows,
                         buffer.num_kv_heads, buffer.head_dim) ||
          !tensor_shape4(info.inputTensors[2], 1, graph.rows,
                         buffer.num_kv_heads, buffer.head_dim) ||
          tensor_dtype(info.inputTensors[0]) != QNN_DATATYPE_FLOAT_32 ||
          tensor_dtype(info.inputTensors[1]) != QNN_DATATYPE_FLOAT_32 ||
          tensor_dtype(info.inputTensors[2]) != QNN_DATATYPE_FLOAT_32) {
        *error = "fused query/current-KV geometry mismatch";
        return false;
      }
      for (uint32_t index : {7u, 8u, 10u, 11u}) {
        if (!tensor_shape4(info.inputTensors[index], 1, 1, 1,
                           buffer.head_dim) ||
            tensor_dtype(info.inputTensors[index]) != QNN_DATATYPE_FLOAT_32) {
          *error = "fused TQ4 sign geometry mismatch";
          return false;
        }
      }
      for (uint32_t index : {9u, 12u}) {
        if (!tensor_shape4(info.inputTensors[index], 1, 1, 1,
                           kCodebookSize) ||
            tensor_dtype(info.inputTensors[index]) != QNN_DATATYPE_FLOAT_32) {
          *error = "fused TQ4 codebook geometry mismatch";
          return false;
        }
      }
      for (uint32_t index = 13; index < 16; ++index) {
        if (!tensor_shape4(info.inputTensors[index], 1, 1, 1, 1) ||
            tensor_dtype(info.inputTensors[index]) != QNN_DATATYPE_INT_32) {
          *error = "fused scalar geometry mismatch";
          return false;
        }
      }
      for (uint32_t index = 0; index < 2; ++index) {
        if (!tensor_shape4(info.inputTensors[3 + index], 1, buffer.num_kv_heads,
                           buffer.max_tokens, packed_coordinates) ||
            tensor_dtype(info.inputTensors[3 + index]) !=
                QNN_DATATYPE_UFIXED_POINT_8) {
          *error = "fused packed plane geometry mismatch";
          return false;
        }
      }
      for (uint32_t index = 2; index < 4; ++index) {
        if (!tensor_shape4(info.inputTensors[3 + index], 1, buffer.num_kv_heads,
                           buffer.max_tokens, 1) ||
            tensor_dtype(info.inputTensors[3 + index]) != QNN_DATATYPE_FLOAT_16) {
          *error = "fused norm plane geometry mismatch";
          return false;
        }
      }
      for (uint32_t index = 0; index < 32; ++index) {
        const bool packed = index < 16;
        if (!tensor_shape4(info.outputTensors[index], 1, 1, graph.rows,
                           packed ? packed_coordinates : 1u) ||
            tensor_dtype(info.outputTensors[index]) !=
                (packed ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16)) {
          *error = "fused current slot geometry mismatch";
          return false;
        }
      }
      if (!tensor_shape4(info.outputTensors[32], 1, graph.rows, query_heads,
                         buffer.head_dim) ||
          tensor_dtype(info.outputTensors[32]) != QNN_DATATYPE_FLOAT_32) {
        *error = "fused context geometry mismatch";
        return false;
      }
      return true;
    }
    const uint32_t expected_inputs = graph.tq4 ? 15u : 7u;
    if (info.numInputTensors != expected_inputs ||
        (info.numOutputTensors != 1 && info.numOutputTensors != 2)) {
      *error = "attention graph I/O arity mismatch";
      return false;
    }
    const uint32_t packed_coordinates =
        graph.tq4 ? buffer.head_dim / 2 : buffer.head_dim;
    if (!tensor_shape4(info.inputTensors[0], 1, graph.rows, query_heads,
                       buffer.head_dim) ||
        tensor_dtype(info.inputTensors[0]) != QNN_DATATYPE_FLOAT_32 ||
        !tensor_shape4(info.inputTensors[1], 1,
                       buffer.num_kv_heads, buffer.max_tokens,
                       packed_coordinates) ||
        !tensor_shape4(info.inputTensors[2], 1,
                       buffer.num_kv_heads, buffer.max_tokens,
                       packed_coordinates)) {
      *error = "attention graph query/KV geometry mismatch";
      return false;
    }
    if (graph.tq4) {
      if (tensor_dtype(info.inputTensors[1]) != QNN_DATATYPE_UFIXED_POINT_8 ||
          tensor_dtype(info.inputTensors[2]) != QNN_DATATYPE_UFIXED_POINT_8 ||
          !tensor_shape4(info.inputTensors[3], 1,
                         buffer.num_kv_heads, buffer.max_tokens, 1) ||
          !tensor_shape4(info.inputTensors[4], 1,
                         buffer.num_kv_heads, buffer.max_tokens, 1) ||
          tensor_dtype(info.inputTensors[3]) != QNN_DATATYPE_FLOAT_16 ||
          tensor_dtype(info.inputTensors[4]) != QNN_DATATYPE_FLOAT_16) {
        *error = "TQ4 attention graph packed/metadata geometry mismatch";
        return false;
      }
      for (uint32_t index : {5u, 6u, 8u, 9u}) {
        if (!tensor_shape4(info.inputTensors[index], 1, 1, 1,
                           buffer.head_dim) ||
            tensor_dtype(info.inputTensors[index]) != QNN_DATATYPE_FLOAT_32) {
          *error = "TQ4 attention graph sign geometry mismatch";
          return false;
        }
      }
      for (uint32_t index : {7u, 10u}) {
        if (!tensor_shape4(info.inputTensors[index], 1, 1, 1,
                           kCodebookSize) ||
            tensor_dtype(info.inputTensors[index]) != QNN_DATATYPE_FLOAT_32) {
          *error = "TQ4 attention graph codebook geometry mismatch";
          return false;
        }
      }
    } else if (tensor_dtype(info.inputTensors[1]) != QNN_DATATYPE_FLOAT_16 ||
               tensor_dtype(info.inputTensors[2]) != QNN_DATATYPE_FLOAT_16) {
      *error = "FP16 attention graph KV dtype mismatch";
      return false;
    }
    const uint32_t scalar_base = graph.tq4 ? 11u : 3u;
    for (uint32_t index = 0; index < 4; ++index) {
      if (!tensor_shape4(info.inputTensors[scalar_base + index], 1, 1, 1, 1) ||
          tensor_dtype(info.inputTensors[scalar_base + index]) !=
              QNN_DATATYPE_INT_32) {
        *error = "attention graph scalar geometry mismatch";
        return false;
      }
    }
    if (!tensor_shape4(info.outputTensors[0], 1, graph.rows, query_heads,
                       buffer.head_dim) ||
        tensor_dtype(info.outputTensors[0]) != QNN_DATATYPE_FLOAT_32) {
      *error = "attention context output geometry mismatch";
      return false;
    }
    if (info.numOutputTensors == 2) {
      uint64_t elements = 0;
      const Qnn_DataType_t dtype = tensor_dtype(info.outputTensors[1]);
      if (!tensor_elements(info.outputTensors[1], &elements) ||
          elements != kProfileWords || dtype != QNN_DATATYPE_FLOAT_32) {
        *error = "attention profile output must be 9 float32 words";
        return false;
      }
    }
    return true;
  }

  Graph* graph_for(bool tq4, uint32_t rows, std::string* error) {
    const bool fused = g_config.fused_tq4;
    const std::string key = std::string(fused ? "fused:" :
                                        (tq4 ? "tq4:" : "fp16:")) +
                            std::to_string(rows);
    auto existing = graphs.find(key);
    if (existing != graphs.end()) return existing->second.get();
    const std::string& path = model_path(tq4, rows, fused);
    if (path.empty()) {
      *error = "no attention model configured for requested encoding/rows";
      return nullptr;
    }

    auto created = std::unique_ptr<Graph>(new Graph());
    Graph& graph = *created;
    graph.rows = rows;
    graph.tq4 = tq4;
    graph.fused = fused;
    Qnn_ErrorHandle_t status =
        qnn.contextCreate(backend, device, nullptr, &graph.context);
    if (status != QNN_SUCCESS) {
      *error = "QnnContext_create(attention) failed rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      return nullptr;
    }
    graph.model_library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (graph.model_library == nullptr) {
      *error = "dlopen(attention model) failed";
      if (graph.context != nullptr) qnn.contextFree(graph.context, nullptr);
      graph.context = nullptr;
      return nullptr;
    }
    auto compose = reinterpret_cast<ComposeFn>(
        dlsym(graph.model_library, "QnnModel_composeGraphs"));
    graph.free_graphs = reinterpret_cast<FreeGraphsFn>(
        dlsym(graph.model_library, "QnnModel_freeGraphsInfo"));
    if (compose == nullptr || graph.free_graphs == nullptr) {
      *error = "attention model compose/free symbols are missing";
      dlclose(graph.model_library);
      graph.model_library = nullptr;
      qnn.contextFree(graph.context, nullptr);
      graph.context = nullptr;
      return nullptr;
    }
    if (compose(backend, qnn, graph.context, nullptr, 0, &graph.graph_list,
                &graph.graph_count, false, qnn_log_callback,
                QNN_LOG_LEVEL_ERROR) != 0 ||
        graph.graph_count != 1 || graph.graph_list == nullptr ||
        graph.graph_list[0] == nullptr) {
      *error = "QnnModel_composeGraphs(attention) failed";
      if (graph.graph_list != nullptr) {
        graph.free_graphs(&graph.graph_list, graph.graph_count);
      }
      graph.graph_list = nullptr;
      dlclose(graph.model_library);
      graph.model_library = nullptr;
      qnn.contextFree(graph.context, nullptr);
      graph.context = nullptr;
      return nullptr;
    }
    graph.info = graph.graph_list[0];
    if (!validate_graph_signature(graph, error)) {
      graph.free_graphs(&graph.graph_list, graph.graph_count);
      graph.graph_list = nullptr;
      graph.info = nullptr;
      dlclose(graph.model_library);
      graph.model_library = nullptr;
      qnn.contextFree(graph.context, nullptr);
      graph.context = nullptr;
      return nullptr;
    }
    status = qnn.graphFinalize(graph.info->graph, nullptr, nullptr);
    if (status != QNN_SUCCESS) {
      *error = "QnnGraph_finalize(attention) failed rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      graph.free_graphs(&graph.graph_list, graph.graph_count);
      graph.graph_list = nullptr;
      graph.info = nullptr;
      dlclose(graph.model_library);
      graph.model_library = nullptr;
      qnn.contextFree(graph.context, nullptr);
      graph.context = nullptr;
      return nullptr;
    }
    Graph* result = created.get();
    graphs.emplace(key, std::move(created));
    return result;
  }

  bool prepare_buffers(Graph* graph, std::string* error) {
    if (graph == nullptr || graph->info == nullptr) {
      *error = "attention graph is unavailable";
      return false;
    }
    Buffers& buffers = graph->buffers;
    if (buffers.ready) return true;
    buffers.clear();
    buffers.tq4 = graph->tq4;
    buffers.has_profile = !graph->fused && graph->info->numOutputTensors == 2;

    uint64_t elements = 0;
    uint64_t query_bytes = 0;
    if (!checked_mul(graph->rows, query_heads, &elements) ||
        !checked_mul(elements, buffer.head_dim, &elements) ||
        !checked_mul(elements, sizeof(float), &query_bytes) ||
        !buffers.query.allocate(query_bytes) ||
        !buffers.output.allocate(query_bytes) ||
        !buffers.scalars.allocate(4 * sizeof(int32_t))) {
      *error = "rpcmem allocation for attention query/output/scalars failed";
      buffers.clear();
      return false;
    }
    buffers.query_bytes = query_bytes;
    if (graph->fused) {
      uint64_t kv_elements = 0;
      uint64_t kv_bytes = 0;
      if (!checked_mul(graph->rows, buffer.num_kv_heads, &kv_elements) ||
          !checked_mul(kv_elements, buffer.head_dim, &kv_elements) ||
          !checked_mul(kv_elements, sizeof(float), &kv_bytes) ||
          !buffers.key.allocate(kv_bytes) ||
          !buffers.value.allocate(kv_bytes)) {
        *error = "rpcmem allocation for fused current K/V failed";
        buffers.clear();
        return false;
      }
      buffers.kv_new_bytes = kv_bytes;
    }
    if (graph->tq4) {
      const uint64_t transform_bytes[kTq4TransformCount] = {
          static_cast<uint64_t>(buffer.head_dim) * sizeof(float),
          static_cast<uint64_t>(buffer.head_dim) * sizeof(float),
          kCodebookSize * sizeof(float),
          static_cast<uint64_t>(buffer.head_dim) * sizeof(float),
          static_cast<uint64_t>(buffer.head_dim) * sizeof(float),
          kCodebookSize * sizeof(float)};
      for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
        if (!buffers.transforms[index].allocate(transform_bytes[index])) {
          *error = "rpcmem allocation for TQ4 transform failed";
          buffers.clear();
          return false;
        }
      }
    }
    if (buffers.has_profile &&
        !buffers.profile.allocate(kProfileWords * sizeof(float))) {
      *error = "rpcmem allocation for attention profile failed";
      buffers.clear();
      return false;
    }

    const int query_fd = buffers.query.fd();
    const int key_fd = graph->fused ? buffers.key.fd() : 0;
    const int value_fd = graph->fused ? buffers.value.fd() : 0;
    const int output_fd = buffers.output.fd();
    const int scalar_fd = buffers.scalars.fd();
    if (query_fd < 0 || output_fd < 0 || scalar_fd < 0 ||
        (graph->fused && (key_fd < 0 || value_fd < 0))) {
      *error = "rpcmem_to_fd(attention buffers) failed";
      buffers.clear();
      return false;
    }
    GraphInfo& info = *graph->info;
    auto register_layer_slices = [&](const TqKvPlaneDescriptor& plane,
                                     const Qnn_Tensor_t& tensor,
                                     std::vector<MemHandle>* handles) -> bool {
      if (handles == nullptr || plane.layer_stride == 0) {
        *error = "attention layer-slice registration contract is invalid";
        return false;
      }
      handles->clear();
      handles->resize(buffer.num_layers);
      for (uint32_t layer = 0; layer < buffer.num_layers; ++layer) {
        uint64_t layer_delta = 0;
        uint64_t layer_offset = 0;
        uint64_t layer_end = 0;
        if (!checked_mul(layer, plane.layer_stride, &layer_delta) ||
            !checked_add(plane.offset, layer_delta, &layer_offset) ||
            !checked_add(layer_offset, plane.layer_stride, &layer_end) ||
            layer_end > layout.allocation_bytes) {
          *error = "attention layer-slice offset exceeds KV allocation";
          return false;
        }
        if (!register_region(graph->context, allocation_fd,
                             layout.allocation_bytes, layer_offset, tensor,
                             &(*handles)[layer], error)) {
          return false;
        }
      }
      return true;
    };
    if (graph->fused) {
      if (!register_region(graph->context, query_fd, query_bytes, 0,
                           info.inputTensors[0], &buffers.query_handle, error) ||
          !register_region(graph->context, key_fd, buffers.kv_new_bytes, 0,
                           info.inputTensors[1], &buffers.key_handle, error) ||
          !register_region(graph->context, value_fd, buffers.kv_new_bytes, 0,
                           info.inputTensors[2], &buffers.value_handle, error) ||
          !register_layer_slices(layout.packed_k, info.inputTensors[3],
                                 &buffers.packed_k_layer_handles) ||
          !register_layer_slices(layout.packed_v, info.inputTensors[4],
                                 &buffers.packed_v_layer_handles) ||
          !register_layer_slices(layout.k_metadata, info.inputTensors[5],
                                 &buffers.k_metadata_layer_handles) ||
          !register_layer_slices(layout.v_metadata, info.inputTensors[6],
                                 &buffers.v_metadata_layer_handles)) {
        buffers.clear();
        return false;
      }
      for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
        const int fd = buffers.transforms[index].fd();
        if (fd < 0 ||
            !register_region(graph->context, fd,
                             buffers.transforms[index].bytes(), 0,
                             info.inputTensors[7 + index],
                             &buffers.transform_handles[index], error)) {
          buffers.clear();
          return false;
        }
      }
      for (uint32_t index = 0; index < 3; ++index) {
        const uint32_t scalar_offset = index == 0 ? 0u : index + 1;
        if (!register_region(graph->context, scalar_fd,
                             4 * sizeof(int32_t), scalar_offset * sizeof(int32_t),
                             info.inputTensors[13 + index],
                             &buffers.scalar_handles[index], error)) {
          buffers.clear();
          return false;
        }
      }
      if (!register_region(graph->context, output_fd, query_bytes, 0,
                           info.outputTensors[32], &buffers.output_handle,
                           error)) {
        buffers.clear();
        return false;
      }
      buffers.ready = true;
      return true;
    }
    if (!register_region(graph->context, query_fd, query_bytes, 0,
                         info.inputTensors[0], &buffers.query_handle, error) ||
        !register_layer_slices(layout.packed_k, info.inputTensors[1],
                               &buffers.packed_k_layer_handles) ||
        !register_layer_slices(layout.packed_v, info.inputTensors[2],
                               &buffers.packed_v_layer_handles)) {
      buffers.clear();
      return false;
    }
    uint32_t scalar_base = 3;
    if (graph->tq4) {
      if (!register_layer_slices(layout.k_metadata, info.inputTensors[3],
                                 &buffers.k_metadata_layer_handles) ||
          !register_layer_slices(layout.v_metadata, info.inputTensors[4],
                                 &buffers.v_metadata_layer_handles)) {
        buffers.clear();
        return false;
      }
      for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
        const uint32_t tensor_index = 5 + index;
        const int fd = buffers.transforms[index].fd();
        if (fd < 0 ||
            !register_region(graph->context, fd,
                             buffers.transforms[index].bytes(), 0,
                             info.inputTensors[tensor_index],
                             &buffers.transform_handles[index], error)) {
          buffers.clear();
          return false;
        }
      }
      scalar_base = 11;
    }
    for (uint32_t index = 0; index < 4; ++index) {
      if (!register_region(graph->context, scalar_fd,
                           4 * sizeof(int32_t), index * sizeof(int32_t),
                           info.inputTensors[scalar_base + index],
                           &buffers.scalar_handles[index], error)) {
        buffers.clear();
        return false;
      }
    }
    if (!register_region(graph->context, output_fd, query_bytes, 0,
                         info.outputTensors[0], &buffers.output_handle,
                         error)) {
      buffers.clear();
      return false;
    }
    if (buffers.has_profile) {
      const int profile_fd = buffers.profile.fd();
      if (profile_fd < 0 ||
          !register_region(graph->context, profile_fd,
                           kProfileWords * sizeof(float), 0,
                           info.outputTensors[1], &buffers.profile_handle,
                           error)) {
        buffers.clear();
        return false;
      }
    }
    buffers.ready = true;
    return true;
  }
};

std::map<uint64_t, std::unique_ptr<Session>> g_sessions;

bool release_shared_runtime_lease(char* error_message,
                                  uint64_t error_message_bytes) {
  if (!g_config.shared_lease_active) return true;
  if (tq_kv_append_htp_release_runtime == nullptr) {
    write_error(error_message, error_message_bytes,
                "append runtime lease provider is unavailable");
    return false;
  }
  std::array<char, 512> release_error{};
  const uint32_t status = tq_kv_append_htp_release_runtime(
      g_config.shared_backend, release_error.data(), release_error.size());
  if (status != TQ_STATUS_OK) {
    write_error(error_message, error_message_bytes,
                release_error[0] != '\0'
                    ? release_error.data()
                    : "append runtime lease release failed");
    return false;
  }
  g_config.shared_lease_active = false;
  g_config.shared_provider = nullptr;
  g_config.shared_backend = nullptr;
  g_config.shared_device = nullptr;
  return true;
}

bool describe_layout(const TqKvBufferDescriptor* buffer,
                     TqKvLayoutDescriptor* layout, std::string* error) {
  if (buffer == nullptr || layout == nullptr) {
    *error = "KV buffer descriptor is null";
    return false;
  }
  *layout = TqKvLayoutDescriptor{};
  layout->struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  layout->struct_bytes = sizeof(*layout);
  std::array<char, 512> layout_error{};
  const uint32_t status = tq_kv_layout_describe(
      buffer, layout, layout_error.data(), layout_error.size());
  if (status != TQ_STATUS_OK) {
    *error = layout_error.data();
    return false;
  }
  const bool tq4 = buffer->encoding == TQ_KV_ENCODING_TURBOQUANT4;
  if (!tq4 && buffer->encoding != TQ_KV_ENCODING_FLOAT16) {
    *error = "unsupported KV encoding";
    return false;
  }
  // cache_layout_version versions the bytes in the allocation, not this C
  // API.  CURRENT_PACKED TQ4 is TQKVDV2/LHTC; the dense FP16 reference cache
  // is F16KVD1/LHTD.  Equating either to TQ_CUSTOM_OP_API_VERSION would
  // incorrectly reject every production TQ4 cache.
  const uint32_t expected_cache_layout_version = tq4 ? 2u : 1u;
  const uint32_t expected_physical_layout =
      tq4 ? TQ_KV_PHYSICAL_LAYOUT_LHTC : TQ_KV_PHYSICAL_LAYOUT_LHTD;
  if (buffer->struct_version != TQ_CUSTOM_OP_API_VERSION ||
      buffer->semantics != TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED ||
      layout->cache_layout_version != expected_cache_layout_version ||
      layout->physical_layout != expected_physical_layout ||
      (layout->flags & TQ_KV_LAYOUT_FLAG_CURRENT_PACKED) == 0 ||
      (layout->flags & TQ_KV_LAYOUT_FLAG_SINGLE_ALLOCATION) == 0 ||
      (layout->flags & TQ_KV_LAYOUT_FLAG_PERSISTENT_PLANES) == 0 ||
      (layout->flags & TQ_KV_LAYOUT_FLAG_DIRECT_PACKED_ATTENTION) == 0 ||
      layout->allocation_identity != buffer->allocation_identity ||
      layout->allocation_bytes != buffer->allocation_bytes ||
      buffer->allocation_base == nullptr) {
    *error = "KV layout is not a CURRENT_PACKED persistent-plane allocation";
    return false;
  }
  const uint64_t expected_token_bytes =
      tq4 ? buffer->head_dim / 2 :
            static_cast<uint64_t>(buffer->head_dim) * sizeof(uint16_t);
  const uint64_t expected_head_stride =
      static_cast<uint64_t>(buffer->max_tokens) * expected_token_bytes;
  const uint64_t expected_layer_stride =
      static_cast<uint64_t>(buffer->num_kv_heads) * expected_head_stride;
  // Mirror the bounded stack workspace and FWHT contract enforced by the QHPI
  // kernel so an unsupported model is rejected during prepare, not at its
  // first graphExecute after append has populated an uncommitted slot.
  if (buffer->head_dim == 0 || buffer->head_dim > 256 ||
      (buffer->head_dim & (buffer->head_dim - 1)) != 0 ||
      (tq4 && (buffer->head_dim % 2 != 0)) ||
      layout->packed_k.token_bytes != expected_token_bytes ||
      layout->packed_v.token_bytes != expected_token_bytes ||
      layout->packed_k.head_stride != expected_head_stride ||
      layout->packed_v.head_stride != expected_head_stride ||
      layout->packed_k.layer_stride != expected_layer_stride ||
      layout->packed_v.layer_stride != expected_layer_stride) {
    *error = "attention graph requires tightly packed CURRENT_PACKED K/V planes";
    return false;
  }
  if (tq4) {
    const uint64_t metadata_head_stride =
        static_cast<uint64_t>(buffer->max_tokens) * sizeof(uint16_t);
    const uint64_t metadata_layer_stride =
        static_cast<uint64_t>(buffer->num_kv_heads) * metadata_head_stride;
    if (layout->persistent_plane_count != 4 ||
        layout->k_metadata.token_bytes != sizeof(uint16_t) ||
        layout->v_metadata.token_bytes != sizeof(uint16_t) ||
        layout->k_metadata.head_stride != metadata_head_stride ||
        layout->v_metadata.head_stride != metadata_head_stride ||
        layout->k_metadata.layer_stride != metadata_layer_stride ||
        layout->v_metadata.layer_stride != metadata_layer_stride) {
      *error = "TQ4 norm metadata plane is not tightly packed";
      return false;
    }
  } else if (layout->persistent_plane_count != 2) {
    *error = "FP16 layout has an unexpected persistent plane count";
    return false;
  }
  return true;
}

uint32_t reject_bytes(const TqDecodeAttentionInvocation* invocation,
                      const char* message, size_t message_bytes) noexcept {
  ++g_counters.rejected_calls;
  if (invocation != nullptr) {
    constexpr char prefix[] = "tq_decode_attention_htp: ";
    char* const destination = invocation->error_message;
    const uint64_t capacity = invocation->error_message_bytes;
    if (destination != nullptr && capacity != 0) {
      const uint64_t bounded = std::min<uint64_t>(
          capacity,
          static_cast<uint64_t>(std::numeric_limits<size_t>::max()));
      const size_t bytes = static_cast<size_t>(bounded);
      const size_t prefix_bytes = sizeof(prefix) - 1;
      const size_t copied_prefix = std::min(prefix_bytes, bytes - 1);
      if (copied_prefix != 0) {
        std::memcpy(destination, prefix, copied_prefix);
      }
      const size_t remaining = bytes - 1 - copied_prefix;
      const size_t copied_message = std::min(message_bytes, remaining);
      if (copied_message != 0) {
        std::memcpy(destination + copied_prefix, message, copied_message);
      }
      destination[copied_prefix + copied_message] = '\0';
    }
  }
  return TQ_STATUS_EXECUTION_ERROR;
}

uint32_t reject(const TqDecodeAttentionInvocation* invocation,
                const char* message) noexcept {
  const char* const safe = message != nullptr ? message : "";
  return reject_bytes(invocation, safe, std::strlen(safe));
}

uint32_t reject(const TqDecodeAttentionInvocation* invocation,
                const std::string& message) noexcept {
  return reject_bytes(invocation, message.data(), message.size());
}

bool calculate_metrics(const TqDecodeAttentionInvocation& invocation,
                       TqDecodeAttentionMetrics* metrics) {
  if (metrics == nullptr) return false;
  *metrics = TqDecodeAttentionMetrics{};
  // The fused graph proves reads through exact causal vector counts and the
  // numerical context comparison.  It deliberately does not materialize
  // decoded K/V on the application CPU merely to reproduce the CPU oracle's
  // diagnostic checksum, so both checksum fields remain zero.
  uint64_t prior = 0;
  if (tq_expected_prior_vector_reads(
          invocation.attention_mask.query_position,
          invocation.attention_mask.query_rows, invocation.query_heads,
          &prior) != TQ_STATUS_OK) {
    return false;
  }
  metrics->prior_key_vectors = prior;
  metrics->prior_value_vectors = prior;

  const uint64_t rows = invocation.attention_mask.query_rows;
  const uint64_t position = invocation.attention_mask.query_position;
  uint64_t causal_positions = 0;
  uint64_t first_term = 0;
  uint64_t triangular = 0;
  if (!checked_mul(rows, position + 1, &first_term) ||
      !checked_mul(rows, rows - 1, &triangular)) {
    return false;
  }
  triangular /= 2;
  if (!checked_add(first_term, triangular, &causal_positions)) return false;
  uint64_t vectors = 0;
  if (!checked_mul(causal_positions, invocation.query_heads, &vectors) ||
      !checked_mul(vectors, 2, &vectors)) {
    return false;
  }
  const uint64_t vector_bytes =
      static_cast<uint64_t>(invocation.kv_buffer->packed_token_bytes) +
      invocation.kv_buffer->metadata_token_bytes;
  return checked_mul(vectors, vector_bytes, &metrics->logical_read_bytes);
}

uint64_t ticks_to_ns(uint64_t ticks, uint64_t frequency) {
  if (frequency == 0) return 0;
  const long double ns = static_cast<long double>(ticks) * 1000000000.0L /
                         static_cast<long double>(frequency);
  if (ns >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  return static_cast<uint64_t>(ns);
}

void accumulate_profile(const uint64_t* profile,
                        TqDecodeAttentionMetrics* metrics) {
  if (profile == nullptr) return;
  if (g_profile[0] == 0) g_profile[0] = profile[0];
  if (g_profile[1] == 0) g_profile[1] = profile[1];
  // A profile schema or qtimer frequency change inside one process would make
  // accumulated buckets meaningless.  Preserve the first header and let the
  // caller see zeroed phase additions from malformed output via validation in
  // the invocation path.
  for (uint32_t index = 2; index < kProfileWords; ++index) {
    g_profile[index] = saturating_add(g_profile[index], profile[index]);
  }
  if (metrics != nullptr && profile[1] != 0) {
    const uint64_t score_ticks = saturating_add(
        saturating_add(profile[2], profile[3]), profile[4]);
    const uint64_t value_ticks = saturating_add(
        saturating_add(profile[5], profile[6]), profile[7]);
    metrics->score_key_ns = ticks_to_ns(score_ticks, profile[1]);
    metrics->value_ns = ticks_to_ns(value_ticks, profile[1]);
  }
}

}  // namespace

extern "C" uint32_t tq_decode_attention_htp_configure(
    const char* backend, const char* arm_package, const char* v81_package,
    const char* fp16_r1, const char* fp16_prefill, const char* tq4_r1,
    const char* tq4_prefill, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (backend == nullptr || arm_package == nullptr || v81_package == nullptr ||
        backend[0] == '\0' || arm_package[0] == '\0' ||
        v81_package[0] == '\0') {
      write_error(error_message, error_message_bytes,
                  "attention adapter configuration is incomplete");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    // Destroy borrower-owned QNN objects before releasing an existing shared
    // lease.  If release fails, keep the lease identity intact and refuse to
    // overwrite the configuration.
    g_sessions.clear();
    if (!release_shared_runtime_lease(error_message, error_message_bytes)) {
      return TQ_STATUS_EXECUTION_ERROR;
    }
    g_config = Config{};
    g_config.backend = backend;
    g_config.arm_package = arm_package;
    g_config.v81_package = v81_package;
    g_config.fp16_r1 = fp16_r1 != nullptr ? fp16_r1 : "";
    g_config.fp16_prefill = fp16_prefill != nullptr ? fp16_prefill : "";
    g_config.tq4_r1 = tq4_r1 != nullptr ? tq4_r1 : "";
    g_config.tq4_prefill = tq4_prefill != nullptr ? tq4_prefill : "";
    g_config.configured = true;
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    write_error(error_message, error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    write_error(error_message, error_message_bytes,
                "unknown attention adapter configuration failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Configure attention as a non-owning client of the append adapter's prepared
// custom-op runtime.  The owner must have registered the combined ARM package
// (append + attention op definitions) and unified V81 skel before this call.
extern "C" uint32_t tq_decode_attention_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    const char* fp16_r1, const char* fp16_prefill, const char* tq4_r1,
    const char* tq4_prefill, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (qnn_provider == nullptr || backend_handle == nullptr ||
        tq_kv_append_htp_release_runtime == nullptr) {
      write_error(error_message, error_message_bytes,
                  "shared attention runtime is incomplete");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    // The caller acquired one append-runtime lease immediately before this
    // call.  First release any older adopted lease after its contexts are gone;
    // the new lease is adopted only after validation and assignment succeed.
    g_sessions.clear();
    if (!release_shared_runtime_lease(error_message, error_message_bytes)) {
      return TQ_STATUS_EXECUTION_ERROR;
    }
    g_config = Config{};
    g_config.fp16_r1 = fp16_r1 != nullptr ? fp16_r1 : "";
    g_config.fp16_prefill = fp16_prefill != nullptr ? fp16_prefill : "";
    g_config.tq4_r1 = tq4_r1 != nullptr ? tq4_r1 : "";
    g_config.tq4_prefill = tq4_prefill != nullptr ? tq4_prefill : "";
    g_config.shared_provider =
        static_cast<const QnnInterface_t*>(qnn_provider);
    g_config.shared_backend =
        static_cast<Qnn_BackendHandle_t>(backend_handle);
    g_config.shared_device = static_cast<Qnn_DeviceHandle_t>(device_handle);
    g_config.shared_lease_active = true;
    g_config.configured = true;
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    write_error(error_message, error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    write_error(error_message, error_message_bytes,
                "unknown shared attention adapter configuration failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_decode_attention_htp_set_granularity(
    uint32_t granularity) {
  try {
    if (granularity != TQ_EXECUTION_GRANULARITY_HEAD &&
        granularity != TQ_EXECUTION_GRANULARITY_LAYER) {
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    // Graphs and their fixed scalar ABI are prepared only after the execution
    // plan is selected.  Changing a live session would make counter evidence
    // ambiguous, so fail closed.
    if (!g_sessions.empty()) return TQ_STATUS_EXECUTION_ERROR;
    g_config.granularity = granularity;
    return TQ_STATUS_OK;
  } catch (...) {
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_decode_attention_htp_configure_fused_tq4(
    const char* tq4_r1, const char* tq4_prefill) {
  try {
    if (!g_config.configured || !g_sessions.empty() || tq4_r1 == nullptr ||
        tq4_prefill == nullptr || tq4_r1[0] == '\0' ||
        tq4_prefill[0] == '\0') {
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    g_config.fused_tq4_r1 = tq4_r1;
    g_config.fused_tq4_prefill = tq4_prefill;
    g_config.fused_tq4 = true;
    g_config.granularity = TQ_EXECUTION_GRANULARITY_LAYER;
    return TQ_STATUS_OK;
  } catch (...) {
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_decode_attention_htp_prepare(
    const TqKvBufferDescriptor* buffer, uint32_t query_heads,
    const uint32_t* row_shapes, uint32_t row_shape_count,
    char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (!g_config.configured) {
      write_error(error_message, error_message_bytes,
                  "attention adapter is not configured");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (buffer == nullptr || query_heads == 0 || row_shapes == nullptr ||
        row_shape_count == 0 || buffer->num_kv_heads == 0 ||
        query_heads % buffer->num_kv_heads != 0) {
      write_error(error_message, error_message_bytes,
                  "attention prepare geometry is incomplete");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    TqKvLayoutDescriptor layout{};
    std::string error;
    if (!describe_layout(buffer, &layout, &error)) {
      write_error(error_message, error_message_bytes, error);
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (!ensure_rpcmem()) {
      write_error(error_message, error_message_bytes,
                  "rpcmem (libcdsprpc.so) is unavailable");
      return TQ_STATUS_EXECUTION_ERROR;
    }
    const int allocation_fd = g_rpc_to_fd(buffer->allocation_base);
    if (allocation_fd < 0) {
      write_error(error_message, error_message_bytes,
                  "KV allocation is not rpcmem/ION backed");
      return TQ_STATUS_INVALID_ARGUMENT;
    }

    auto session_it = g_sessions.find(buffer->allocation_identity);
    if (session_it == g_sessions.end()) {
      auto created = std::unique_ptr<Session>(new Session());
      created->buffer = *buffer;
      created->layout = layout;
      created->query_heads = query_heads;
      created->allocation_fd = allocation_fd;
      if (!created->initialize(&error)) {
        write_error(error_message, error_message_bytes, error);
        return TQ_STATUS_EXECUTION_ERROR;
      }
      session_it =
          g_sessions.emplace(buffer->allocation_identity, std::move(created))
              .first;
      ++g_counters.sessions_created;
    }
    Session& session = *session_it->second;
    if (!session.descriptor_matches(*buffer, query_heads)) {
      write_error(error_message, error_message_bytes,
                  "KV allocation identity was reused with different geometry");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    const bool tq4 = buffer->encoding == TQ_KV_ENCODING_TURBOQUANT4;
    if (g_config.fused_tq4 && !tq4) {
      write_error(error_message, error_message_bytes,
                  "fused Encode-Append-Attention supports TQ4 only");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t bucket_count =
        static_cast<uint64_t>(buffer->max_tokens) + UINT64_C(1);
    if (bucket_count >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      write_error(error_message, error_message_bytes,
                  "attention sequence bucket capacity exceeds size_t");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    if (g_sequence_buckets.size() < static_cast<size_t>(bucket_count)) {
      g_sequence_buckets.resize(static_cast<size_t>(bucket_count));
    }
    for (uint32_t index = 0; index < row_shape_count; ++index) {
      const uint32_t rows = row_shapes[index];
      if (rows == 0 || rows > buffer->max_tokens) {
        write_error(error_message, error_message_bytes,
                    "attention prepare row shape is invalid");
        return TQ_STATUS_INVALID_ARGUMENT;
      }
      Graph* graph = session.graph_for(tq4, rows, &error);
      if (graph == nullptr || !session.prepare_buffers(graph, &error)) {
        write_error(error_message, error_message_bytes, error);
        return TQ_STATUS_EXECUTION_ERROR;
      }
    }
    return TQ_STATUS_OK;
  } catch (const std::bad_alloc&) {
    write_error(error_message, error_message_bytes,
                "out of memory during attention prepare");
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (const std::exception& error) {
    write_error(error_message, error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    write_error(error_message, error_message_bytes,
                "unknown HTP attention prepare failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_encode_append_attention_htp_prepare_slots(
    const TqKvBufferDescriptor* buffer, const uint32_t* rows,
    const uint32_t* positions, uint32_t count, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (!g_config.configured || !g_config.fused_tq4 || buffer == nullptr ||
        rows == nullptr || positions == nullptr || count == 0 || count > 65536) {
      write_error(error_message, error_message_bytes, "invalid fused current-slot schedule");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    const auto found = g_sessions.find(buffer->allocation_identity);
    if (found == g_sessions.end() ||
        !found->second->descriptor_matches(*buffer, found->second->query_heads)) {
      write_error(error_message, error_message_bytes, "fused allocation must be prepared before slots");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    Session& session = *found->second;
    session.fused_slots_ready = false;
    std::set<std::pair<uint32_t, uint32_t>> schedule;
    uint64_t slot_positions = 0;
    for (const auto& entry : session.graphs)
      slot_positions += entry.second->buffers.current_slots.size();
    for (uint32_t index = 0; index < count; ++index) {
      const auto graph = session.graphs.find("fused:" + std::to_string(rows[index]));
      if (rows[index] == 0 || positions[index] > buffer->max_tokens ||
          rows[index] > buffer->max_tokens - positions[index] ||
          graph == session.graphs.end() || !graph->second->buffers.ready ||
          !graph->second->fused || !graph->second->tq4) {
        write_error(error_message, error_message_bytes, "fused slot row graph or position is invalid");
        return TQ_STATUS_INVALID_ARGUMENT;
      }
      if (graph->second->buffers.current_slots.count(positions[index]) == 0)
        schedule.emplace(rows[index], positions[index]);
    }
    uint64_t total_handles = 0;
    if (!checked_add(slot_positions, schedule.size(), &slot_positions) ||
        !checked_mul(slot_positions, buffer->num_layers, &total_handles) ||
        !checked_mul(total_handles, UINT64_C(32), &total_handles) ||
        total_handles > UINT64_C(65536)) {
      write_error(error_message, error_message_bytes, "fused slot schedule exceeds 65536 persistent handles");
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    // Keep newly registered handles private until the complete schedule is
    // prepared. RAII unwinds a failed registration without touching KV bytes.
    std::map<std::pair<uint32_t, uint32_t>, Buffers::CurrentSlotHandles> pending;
    for (const auto& shape_position : schedule) {
      const uint32_t row_count = shape_position.first;
      const uint32_t position = shape_position.second;
      Graph& graph = *session.graphs.at("fused:" + std::to_string(row_count));
      auto& handles = pending[shape_position];
      handles.resize(buffer->num_layers);
      const TqKvPlaneDescriptor* planes[] = {&session.layout.packed_k,
          &session.layout.packed_v, &session.layout.k_metadata, &session.layout.v_metadata};
      for (uint32_t layer = 0; layer < buffer->num_layers; ++layer) {
        for (uint32_t output = 0; output < 32; ++output) {
          const auto& plane = *planes[output / 8];
          uint64_t offset = plane.offset, delta = 0, bytes = 0, end = 0;
          if (!checked_mul(layer, plane.layer_stride, &delta) ||
              !checked_add(offset, delta, &offset) ||
              !checked_mul(output % 8, plane.head_stride, &delta) ||
              !checked_add(offset, delta, &offset) ||
              !checked_mul(position, plane.token_bytes, &delta) ||
              !checked_add(offset, delta, &offset) ||
              !checked_mul(row_count, plane.token_bytes, &bytes) ||
              !checked_add(offset, bytes, &end) || end > session.layout.allocation_bytes) {
            write_error(error_message, error_message_bytes, "fused current slot exceeds allocation");
            return TQ_STATUS_INVALID_ARGUMENT;
          }
          std::string error;
          if (!session.register_region(graph.context, session.allocation_fd,
                  session.layout.allocation_bytes, offset, graph.info->outputTensors[output],
                  &handles[layer][output], &error)) {
            write_error(error_message, error_message_bytes, error);
            return TQ_STATUS_EXECUTION_ERROR;
          }
        }
      }
    }
    for (auto& entry : pending) {
      session.graphs.at("fused:" + std::to_string(entry.first.first))->buffers.current_slots.emplace(
          entry.first.second, std::move(entry.second));
    }
    session.fused_slots_ready = true;
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    write_error(error_message, error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    write_error(error_message, error_message_bytes, "unknown fused slot prepare failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

extern "C" uint32_t tq_decode_attention_htp(
    const TqDecodeAttentionInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  const PerfClock::time_point total_started = PerfClock::now();
  try {
    const uint32_t validation = tq_decode_attention_validate(invocation);
    if (validation != TQ_STATUS_OK) {
      ++g_counters.rejected_calls;
      return validation;
    }
    if (!g_config.configured) {
      return reject(invocation, "adapter is not configured");
    }
    if (g_config.fused_tq4) {
      return reject(invocation,
                    "fused execution requires tq_encode_append_attention_htp");
    }
    const TqKvBufferDescriptor& buffer = *invocation->kv_buffer;
    auto session_it = g_sessions.find(buffer.allocation_identity);
    if (session_it == g_sessions.end()) {
      return reject(invocation, "allocation was not prepared");
    }
    Session& session = *session_it->second;
    if (!session.descriptor_matches(buffer, invocation->query_heads)) {
      return reject(invocation, "prepared KV geometry changed");
    }
    const bool tq4 = buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4;
    const uint32_t rows = invocation->attention_mask.query_rows;
    const std::string graph_key = std::string(tq4 ? "tq4:" : "fp16:") +
                                  std::to_string(rows);
    auto graph_it = session.graphs.find(graph_key);
    if (graph_it == session.graphs.end() ||
        !graph_it->second->buffers.ready) {
      return reject(invocation, "requested row shape was not prepared");
    }
    Graph& graph = *graph_it->second;
    Buffers& buffers = graph.buffers;
    const uint32_t actual_layer = invocation->layer;
    if (actual_layer >= buffers.packed_k_layer_handles.size() ||
        actual_layer >= buffers.packed_v_layer_handles.size() ||
        !buffers.packed_k_layer_handles[actual_layer].valid() ||
        !buffers.packed_v_layer_handles[actual_layer].valid() ||
        (tq4 &&
         (actual_layer >= buffers.k_metadata_layer_handles.size() ||
          actual_layer >= buffers.v_metadata_layer_handles.size() ||
          !buffers.k_metadata_layer_handles[actual_layer].valid() ||
          !buffers.v_metadata_layer_handles[actual_layer].valid()))) {
      return reject(invocation,
                    "invocation layer has no persistent KV slice handles");
    }
    if (invocation->attention_mask.sequence_length >=
        g_sequence_buckets.size()) {
      // prepare sizes this table from the immutable cache capacity.
      return reject(invocation, "sequence-length profile bucket is unavailable");
    }

    // Fail closed before any graph execution.  Structural transform checks are
    // already shared with the CPU validator; only Q finiteness is additional.
    for (uint64_t index = 0; index < invocation->query.element_count; ++index) {
      if (!std::isfinite(invocation->query.data[index])) {
        return reject(invocation, "query contains a non-finite value");
      }
    }
    TqDecodeAttentionMetrics metrics{};
    if (!calculate_metrics(*invocation, &metrics)) {
      return reject(invocation, "attention read metrics overflow");
    }
    if (invocation->layer > static_cast<uint32_t>(
                                std::numeric_limits<int32_t>::max()) ||
        invocation->attention_mask.query_position >
            static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
        invocation->attention_mask.sequence_length >
            static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      return reject(invocation, "attention scalar exceeds int32 graph ABI");
    }

    const PerfClock::time_point query_copy_started = PerfClock::now();
    std::memcpy(buffers.query.data(), invocation->query.data,
                static_cast<size_t>(buffers.query_bytes));
    g_counters.input_copy_ns = saturating_add(
        g_counters.input_copy_ns, elapsed_ns(query_copy_started));
    ++g_counters.input_copies;
    g_counters.input_copy_bytes = saturating_add(
        g_counters.input_copy_bytes, buffers.query_bytes);

    if (tq4) {
      const float* transform_sources[kTq4TransformCount] = {
          invocation->k_transform.signs_in,
          invocation->k_transform.signs_out,
          invocation->k_transform.codebook,
          invocation->v_transform.signs_in,
          invocation->v_transform.signs_out,
          invocation->v_transform.codebook};
      const PerfClock::time_point transform_started = PerfClock::now();
      for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
        const uint64_t bytes = buffers.transforms[index].bytes();
        std::memcpy(buffers.transforms[index].data(), transform_sources[index],
                    static_cast<size_t>(bytes));
        ++g_counters.input_copies;
        g_counters.input_copy_bytes =
            saturating_add(g_counters.input_copy_bytes, bytes);
      }
      g_counters.transform_copy_ns = saturating_add(
          g_counters.transform_copy_ns, elapsed_ns(transform_started));
    }

    const PerfClock::time_point scalar_copy_started = PerfClock::now();
    auto* const scalars = static_cast<int32_t*>(buffers.scalars.data());
    // The selected memhandles already point at the actual application layer.
    // The graph tensor has shape [1,H,T,C], so its local layer coordinate is 0.
    scalars[0] = 0;
    scalars[1] =
        static_cast<int32_t>(invocation->attention_mask.query_position);
    scalars[2] =
        static_cast<int32_t>(invocation->attention_mask.sequence_length);
    scalars[3] = -1;
    g_counters.input_copy_ns = saturating_add(
        g_counters.input_copy_ns, elapsed_ns(scalar_copy_started));
    std::fill_n(static_cast<float*>(buffers.output.data()),
                static_cast<size_t>(invocation->context.element_count),
                std::numeric_limits<float>::quiet_NaN());
    if (buffers.has_profile) {
      std::memset(buffers.profile.data(), 0,
                  static_cast<size_t>(buffers.profile.bytes()));
    }

    GraphInfo& info = *graph.info;
    std::vector<Qnn_Tensor_t> inputs(info.inputTensors,
                                     info.inputTensors + info.numInputTensors);
    tensor_set_handle(&inputs[0], buffers.query_handle.get());
    tensor_set_handle(&inputs[1],
                      buffers.packed_k_layer_handles[actual_layer].get());
    tensor_set_handle(&inputs[2],
                      buffers.packed_v_layer_handles[actual_layer].get());
    uint32_t scalar_base = 3;
    if (tq4) {
      tensor_set_handle(
          &inputs[3], buffers.k_metadata_layer_handles[actual_layer].get());
      tensor_set_handle(
          &inputs[4], buffers.v_metadata_layer_handles[actual_layer].get());
      for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
        tensor_set_handle(&inputs[5 + index],
                          buffers.transform_handles[index].get());
      }
      scalar_base = 11;
    }
    for (uint32_t index = 0; index < 4; ++index) {
      tensor_set_handle(&inputs[scalar_base + index],
                        buffers.scalar_handles[index].get());
    }
    std::vector<Qnn_Tensor_t> outputs(
        info.outputTensors, info.outputTensors + info.numOutputTensors);
    tensor_set_handle(&outputs[0], buffers.output_handle.get());
    if (buffers.has_profile) {
      tensor_set_handle(&outputs[1], buffers.profile_handle.get());
    }

    const uint32_t execute_count =
        g_config.granularity == TQ_EXECUTION_GRANULARITY_HEAD
            ? invocation->query_heads
            : 1u;
    uint64_t execute_elapsed = 0;
    std::array<uint64_t, kProfileWords> profile_accumulator{};
    for (uint32_t execute_index = 0; execute_index < execute_count;
         ++execute_index) {
      const PerfClock::time_point selector_copy_started = PerfClock::now();
      scalars[3] = g_config.granularity == TQ_EXECUTION_GRANULARITY_HEAD
                       ? static_cast<int32_t>(execute_index)
                       : -1;
      g_counters.input_copy_ns = saturating_add(
          g_counters.input_copy_ns, elapsed_ns(selector_copy_started));
      ++g_counters.input_copies;
      g_counters.input_copy_bytes = saturating_add(
          g_counters.input_copy_bytes, 4 * sizeof(int32_t));
      if (buffers.has_profile) {
        std::memset(buffers.profile.data(), 0,
                    static_cast<size_t>(buffers.profile.bytes()));
      }
      const PerfClock::time_point execute_started = PerfClock::now();
      const Qnn_ErrorHandle_t status = session.qnn.graphExecute(
          info.graph, inputs.data(), static_cast<uint32_t>(inputs.size()),
          outputs.data(), static_cast<uint32_t>(outputs.size()), nullptr,
          nullptr);
      const uint64_t one_execute_elapsed = elapsed_ns(execute_started);
      execute_elapsed = saturating_add(execute_elapsed, one_execute_elapsed);
      g_counters.execute_ns =
          saturating_add(g_counters.execute_ns, one_execute_elapsed);
      if (status != QNN_SUCCESS) {
        return reject(invocation, "QnnGraph_execute failed rc=" +
                                      std::to_string(
                                          static_cast<unsigned long long>(status)));
      }
      ++g_counters.graph_executes;
      if (buffers.has_profile) {
        const auto* one_profile =
            static_cast<const float*>(buffers.profile.data());
        for (uint32_t index = 0; index < kProfileWords; ++index) {
          if (!std::isfinite(one_profile[index]) || one_profile[index] < 0.0f ||
              one_profile[index] >
                  static_cast<float>(std::numeric_limits<uint32_t>::max())) {
            return reject(invocation,
                          "HTP attention profile contains an invalid value");
          }
        }
        if (execute_index == 0) {
          profile_accumulator[0] =
              static_cast<uint64_t>(std::llround(one_profile[0]));
          profile_accumulator[1] =
              static_cast<uint64_t>(std::llround(one_profile[1]));
        }
        for (uint32_t index = 2; index < kProfileWords; ++index) {
          profile_accumulator[index] = saturating_add(
              profile_accumulator[index],
              static_cast<uint64_t>(std::llround(one_profile[index])));
        }
      }
#ifdef TQ_DECODE_ATTENTION_FAULT_INJECTION
      ++g_fault_successful_graph_executes;
      const int64_t fail_after = fault_after_successful_executes();
      if (fail_after > 0 &&
          g_fault_successful_graph_executes ==
              static_cast<uint64_t>(fail_after)) {
      // This is intentionally after a real successful graphExecute and before
      // any application context/metrics publication.  It verifies that the
      // caller can fail closed and retry the same read-only attention request
      // on the live session without CPU fallback or a sequence commit.
        return reject(
            invocation,
            "injected failure after successful HTP attention graphExecute "
            "(TQ_DECODE_ATTENTION_HTP_FAIL_AFTER_EXECUTES; "
            "TQ_DECODE_ATTENTION_FAULT_HOOK_ACTIVE)");
      }
#endif
    }
    if (buffers.has_profile) {
      auto* aggregate = static_cast<float*>(buffers.profile.data());
      for (uint32_t index = 0; index < kProfileWords; ++index) {
        aggregate[index] = static_cast<float>(profile_accumulator[index]);
      }
    }

    const float* const device_output =
        static_cast<const float*>(buffers.output.data());
    for (uint64_t index = 0; index < invocation->context.element_count;
         ++index) {
      if (!std::isfinite(device_output[index])) {
        return reject(invocation, "HTP attention produced non-finite output");
      }
    }
    std::array<uint64_t, kProfileWords> call_profile{};
    if (buffers.has_profile) {
      const auto* const float_profile =
          static_cast<const float*>(buffers.profile.data());
      for (uint32_t index = 0; index < kProfileWords; ++index) {
        const float value = float_profile[index];
        if (!std::isfinite(value) || value < 0.0f ||
            value > static_cast<float>(std::numeric_limits<uint32_t>::max())) {
          return reject(invocation,
                        "HTP attention profile contains an invalid value");
        }
        call_profile[index] = static_cast<uint64_t>(std::llround(value));
      }
      uint64_t component_ticks = 0;
      bool profile_sum_valid = true;
      for (uint32_t index = 2; index <= 7; ++index) {
        uint64_t next = 0;
        if (!checked_add(component_ticks, call_profile[index], &next)) {
          profile_sum_valid = false;
          break;
        }
        component_ticks = next;
      }
      // The instrumented QHPI kernels currently publish schema 1 against the
      // SM8850 19.2 MHz qtimer.  Validate each invocation before its context is
      // copied to the application: aggregate-only validation could allow one
      // malformed call to borrow timing slack from another call.
      if (call_profile[0] != 1 ||
          call_profile[1] != UINT64_C(19200000) ||
          call_profile[8] == 0 || !profile_sum_valid ||
          call_profile[8] < component_ticks ||
          (g_profile[0] != 0 && g_profile[0] != call_profile[0]) ||
          (g_profile[1] != 0 && g_profile[1] != call_profile[1])) {
        return reject(invocation, "HTP attention profile header is invalid");
      }
      const uint64_t score_ticks = saturating_add(
          saturating_add(call_profile[2], call_profile[3]), call_profile[4]);
      const uint64_t value_ticks = saturating_add(
          saturating_add(call_profile[5], call_profile[6]), call_profile[7]);
      metrics.score_key_ns = ticks_to_ns(score_ticks, call_profile[1]);
      metrics.value_ns = ticks_to_ns(value_ticks, call_profile[1]);
    }
    const PerfClock::time_point output_copy_started = PerfClock::now();
    std::memcpy(invocation->context.data, device_output,
                static_cast<size_t>(buffers.query_bytes));
    g_counters.output_copy_ns = saturating_add(
        g_counters.output_copy_ns, elapsed_ns(output_copy_started));
    ++g_counters.output_copies;
    g_counters.output_copy_bytes = saturating_add(
        g_counters.output_copy_bytes, buffers.query_bytes);

    const uint64_t attention_total_elapsed = elapsed_ns(total_started);
    const uint32_t sequence_length =
        invocation->attention_mask.sequence_length;
    SequenceBucket& bucket = g_sequence_buckets[sequence_length];
    bucket.calls = saturating_add(bucket.calls, 1);
    bucket.execute_ns = saturating_add(bucket.execute_ns, execute_elapsed);
    bucket.total_ns =
        saturating_add(bucket.total_ns, attention_total_elapsed);
    if (buffers.has_profile) {
      if (bucket.profile[0] == 0) bucket.profile[0] = call_profile[0];
      if (bucket.profile[1] == 0) bucket.profile[1] = call_profile[1];
      for (uint32_t index = 2; index < kProfileWords; ++index) {
        bucket.profile[index] =
            saturating_add(bucket.profile[index], call_profile[index]);
      }
      accumulate_profile(call_profile.data(), nullptr);
    }
    *invocation->metrics = metrics;
    ++g_counters.htp_attention_calls;
    g_counters.attention_total_ns = saturating_add(
        g_counters.attention_total_ns, attention_total_elapsed);
    return TQ_STATUS_OK;
  } catch (const std::bad_alloc&) {
    return reject(invocation, "out of memory");
  } catch (const std::exception& error) {
    return reject(invocation, error.what());
  } catch (...) {
    return reject(invocation, "unknown HTP decode-attention failure");
  }
}

extern "C" uint32_t tq_encode_append_attention_htp(
    const TqKvAppendInvocation* append,
    const TqDecodeAttentionInvocation* attention) {
  if (append == nullptr || attention == nullptr) {
    return TQ_STATUS_INVALID_ARGUMENT;
  }
  const PerfClock::time_point total_started = PerfClock::now();
  auto reject_both = [&](const std::string& message) -> uint32_t {
    std::string append_message = "tq_encode_append_attention_htp: " + message;
    write_error(append->error_message, append->error_message_bytes,
                append_message);
    return reject(attention, message);
  };
  try {
    const uint32_t append_validation = tq_kv_append_validate(append);
    if (append_validation != TQ_STATUS_OK) {
      ++g_counters.rejected_calls;
      return append_validation;
    }
    const uint32_t attention_validation =
        tq_decode_attention_validate(attention);
    if (attention_validation != TQ_STATUS_OK) {
      ++g_counters.rejected_calls;
      return attention_validation;
    }
    if (!g_config.configured || !g_config.fused_tq4) {
      return reject_both("fused TQ4 adapter is not configured");
    }
    if (append->kv_buffer != attention->kv_buffer ||
        append->kv_buffer == nullptr ||
        append->kv_buffer->encoding != TQ_KV_ENCODING_TURBOQUANT4 ||
        append->layer != attention->layer ||
        append->position != attention->attention_mask.query_position ||
        append->rows != attention->attention_mask.query_rows ||
        append->kv_heads != attention->kv_heads ||
        append->head_dim != attention->head_dim ||
        attention->attention_mask.sequence_length !=
            append->position + append->rows) {
      return reject_both("append and attention invocation geometry differs");
    }
    const TqKvBufferDescriptor& buffer = *append->kv_buffer;
    auto session_it = g_sessions.find(buffer.allocation_identity);
    if (session_it == g_sessions.end()) {
      return reject_both("allocation was not prepared");
    }
    Session& session = *session_it->second;
    if (!session.descriptor_matches(buffer, attention->query_heads)) {
      return reject_both("prepared KV geometry changed");
    }
    const std::string graph_key = "fused:" + std::to_string(append->rows);
    auto graph_it = session.graphs.find(graph_key);
    if (graph_it == session.graphs.end() ||
        !graph_it->second->buffers.ready) {
      return reject_both("requested fused row shape was not prepared");
    }
    Graph& graph = *graph_it->second;
    Buffers& buffers = graph.buffers;
    if (!graph.fused || !graph.tq4) {
      return reject_both("prepared graph is not fused TQ4");
    }
    const auto slot = buffers.current_slots.find(append->position);
    if (!session.fused_slots_ready || slot == buffers.current_slots.end() ||
        append->layer >= slot->second.size()) {
      return reject_both("fused position has no prepared current-slot handles");
    }
    const uint32_t actual_layer = append->layer;
    if (actual_layer >= buffers.packed_k_layer_handles.size() ||
        actual_layer >= buffers.packed_v_layer_handles.size() ||
        actual_layer >= buffers.k_metadata_layer_handles.size() ||
        actual_layer >= buffers.v_metadata_layer_handles.size() ||
        !buffers.packed_k_layer_handles[actual_layer].valid() ||
        !buffers.packed_v_layer_handles[actual_layer].valid() ||
        !buffers.k_metadata_layer_handles[actual_layer].valid() ||
        !buffers.v_metadata_layer_handles[actual_layer].valid()) {
      return reject_both("invocation layer has no persistent KV plane handles");
    }
    if (attention->attention_mask.sequence_length >=
        g_sequence_buckets.size()) {
      return reject_both("sequence-length profile bucket is unavailable");
    }
    if (append->position >
            static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
        attention->attention_mask.sequence_length >
            static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      return reject_both("fused scalar exceeds int32 graph ABI");
    }
    for (uint64_t index = 0; index < attention->query.element_count; ++index) {
      if (!std::isfinite(attention->query.data[index])) {
        return reject_both("query contains a non-finite value");
      }
    }
    for (uint64_t index = 0; index < append->k_new.element_count; ++index) {
      if (!std::isfinite(append->k_new.data[index]) ||
          !std::isfinite(append->v_new.data[index])) {
        return reject_both("current K/V contains a non-finite value");
      }
    }
    const float* transform_sources[kTq4TransformCount] = {
        attention->k_transform.signs_in,
        attention->k_transform.signs_out,
        attention->k_transform.codebook,
        attention->v_transform.signs_in,
        attention->v_transform.signs_out,
        attention->v_transform.codebook};
    const uint32_t transform_counts[kTq4TransformCount] = {
        attention->head_dim, attention->head_dim, kCodebookSize,
        attention->head_dim, attention->head_dim, kCodebookSize};
    for (uint32_t transform = 0; transform < kTq4TransformCount; ++transform) {
      for (uint32_t index = 0; index < transform_counts[transform]; ++index) {
        if (!std::isfinite(transform_sources[transform][index])) {
          return reject_both("TQ4 transform contains a non-finite value");
        }
      }
    }

    TqDecodeAttentionMetrics attention_metrics{};
    if (!calculate_metrics(*attention, &attention_metrics)) {
      return reject_both("attention read metrics overflow");
    }
    const PerfClock::time_point input_copy_started = PerfClock::now();
    std::memcpy(buffers.query.data(), attention->query.data,
                static_cast<size_t>(buffers.query_bytes));
    std::memcpy(buffers.key.data(), append->k_new.data,
                static_cast<size_t>(buffers.kv_new_bytes));
    std::memcpy(buffers.value.data(), append->v_new.data,
                static_cast<size_t>(buffers.kv_new_bytes));
    g_counters.input_copies = saturating_add(g_counters.input_copies, 3);
    g_counters.input_copy_bytes = saturating_add(
        g_counters.input_copy_bytes,
        saturating_add(buffers.query_bytes,
                       saturating_add(buffers.kv_new_bytes,
                                      buffers.kv_new_bytes)));
    g_counters.input_copy_ns = saturating_add(
        g_counters.input_copy_ns, elapsed_ns(input_copy_started));

    const PerfClock::time_point transform_started = PerfClock::now();
    for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
      const uint64_t bytes = buffers.transforms[index].bytes();
      std::memcpy(buffers.transforms[index].data(), transform_sources[index],
                  static_cast<size_t>(bytes));
      ++g_counters.input_copies;
      g_counters.input_copy_bytes =
          saturating_add(g_counters.input_copy_bytes, bytes);
    }
    g_counters.transform_copy_ns = saturating_add(
        g_counters.transform_copy_ns, elapsed_ns(transform_started));

    const PerfClock::time_point scalar_started = PerfClock::now();
    auto* const scalars = static_cast<int32_t*>(buffers.scalars.data());
    scalars[0] = static_cast<int32_t>(append->position);
    scalars[1] = 0;
    scalars[2] =
        static_cast<int32_t>(attention->attention_mask.sequence_length);
    scalars[3] = -1;
    ++g_counters.input_copies;
    g_counters.input_copy_bytes =
        saturating_add(g_counters.input_copy_bytes, 4 * sizeof(int32_t));
    g_counters.input_copy_ns = saturating_add(
        g_counters.input_copy_ns, elapsed_ns(scalar_started));
    std::fill_n(static_cast<float*>(buffers.output.data()),
                static_cast<size_t>(attention->context.element_count),
                std::numeric_limits<float>::quiet_NaN());

    GraphInfo& info = *graph.info;
    std::vector<Qnn_Tensor_t> inputs(
        info.inputTensors, info.inputTensors + info.numInputTensors);
    tensor_set_handle(&inputs[0], buffers.query_handle.get());
    tensor_set_handle(&inputs[1], buffers.key_handle.get());
    tensor_set_handle(&inputs[2], buffers.value_handle.get());
    tensor_set_handle(&inputs[3], buffers.packed_k_layer_handles[actual_layer].get());
    tensor_set_handle(&inputs[4], buffers.packed_v_layer_handles[actual_layer].get());
    tensor_set_handle(&inputs[5], buffers.k_metadata_layer_handles[actual_layer].get());
    tensor_set_handle(&inputs[6], buffers.v_metadata_layer_handles[actual_layer].get());
    for (uint32_t index = 0; index < kTq4TransformCount; ++index) {
      tensor_set_handle(&inputs[7 + index],
                        buffers.transform_handles[index].get());
    }
    for (uint32_t index = 0; index < 3; ++index) {
      tensor_set_handle(&inputs[13 + index], buffers.scalar_handles[index].get());
    }
    std::vector<Qnn_Tensor_t> outputs(
        info.outputTensors, info.outputTensors + info.numOutputTensors);
    for (uint32_t index = 0; index < 32; ++index)
      tensor_set_handle(&outputs[index], slot->second[actual_layer][index].get());
    tensor_set_handle(&outputs[32], buffers.output_handle.get());

    const PerfClock::time_point execute_started = PerfClock::now();
    const Qnn_ErrorHandle_t status = session.qnn.graphExecute(
        info.graph, inputs.data(), static_cast<uint32_t>(inputs.size()),
        outputs.data(), static_cast<uint32_t>(outputs.size()), nullptr,
        nullptr);
    const uint64_t execute_elapsed = elapsed_ns(execute_started);
    g_counters.execute_ns =
        saturating_add(g_counters.execute_ns, execute_elapsed);
    if (status != QNN_SUCCESS) {
      return reject_both(
          "QnnGraph_execute(fused encode-append-attention) failed rc=" +
          std::to_string(static_cast<unsigned long long>(status)));
    }
    ++g_counters.graph_executes;

    const float* const device_output =
        static_cast<const float*>(buffers.output.data());
    for (uint64_t index = 0; index < attention->context.element_count; ++index) {
      if (!std::isfinite(device_output[index])) {
        return reject_both("fused HTP op produced non-finite context");
      }
    }
    const PerfClock::time_point output_copy_started = PerfClock::now();
    std::memcpy(attention->context.data, device_output,
                static_cast<size_t>(buffers.query_bytes));
    g_counters.output_copy_ns = saturating_add(
        g_counters.output_copy_ns, elapsed_ns(output_copy_started));
    ++g_counters.output_copies;
    g_counters.output_copy_bytes = saturating_add(
        g_counters.output_copy_bytes, buffers.query_bytes);

    TqKvAppendMetrics append_metrics{};
    append_metrics.logical_append_bytes =
        static_cast<uint64_t>(append->rows) * append->kv_heads * 2 *
        (static_cast<uint64_t>(buffer.packed_token_bytes) +
         buffer.metadata_token_bytes);
    const uint64_t total_elapsed = elapsed_ns(total_started);
    if (append->collect_performance != 0) {
      append_metrics.append_ns = total_elapsed;
    }
    *append->metrics = append_metrics;
    *attention->metrics = attention_metrics;

    SequenceBucket& bucket =
        g_sequence_buckets[attention->attention_mask.sequence_length];
    bucket.calls = saturating_add(bucket.calls, 1);
    bucket.execute_ns = saturating_add(bucket.execute_ns, execute_elapsed);
    bucket.total_ns = saturating_add(bucket.total_ns, total_elapsed);
    ++g_counters.htp_attention_calls;
    g_counters.attention_total_ns =
        saturating_add(g_counters.attention_total_ns, total_elapsed);
    return TQ_STATUS_OK;
  } catch (const std::bad_alloc&) {
    return reject_both("out of memory");
  } catch (const std::exception& error) {
    return reject_both(error.what());
  } catch (...) {
    return reject_both("unknown fused HTP execution failure");
  }
}

extern "C" void tq_decode_attention_htp_counters(
    uint64_t* calls, uint64_t* executes, uint64_t* input_copies,
    uint64_t* input_copy_bytes, uint64_t* output_copies,
    uint64_t* output_copy_bytes, uint64_t* kv_output_staging,
    uint64_t* persistent_registrations, uint64_t* plane_reregistrations,
    uint64_t* rejected) {
  if (calls != nullptr) *calls = g_counters.htp_attention_calls;
  if (executes != nullptr) *executes = g_counters.graph_executes;
  if (input_copies != nullptr) *input_copies = g_counters.input_copies;
  if (input_copy_bytes != nullptr)
    *input_copy_bytes = g_counters.input_copy_bytes;
  if (output_copies != nullptr) *output_copies = g_counters.output_copies;
  if (output_copy_bytes != nullptr)
    *output_copy_bytes = g_counters.output_copy_bytes;
  // Context must cross HTP->application memory, but K/V never does.  This
  // counter specifically records KV-output/full-cache staging and is therefore
  // structurally zero.
  if (kv_output_staging != nullptr) *kv_output_staging = 0;
  if (persistent_registrations != nullptr)
    *persistent_registrations = g_counters.persistent_mem_registrations;
  if (plane_reregistrations != nullptr)
    *plane_reregistrations = g_counters.plane_reregistrations;
  if (rejected != nullptr) *rejected = g_counters.rejected_calls;
}

extern "C" void tq_decode_attention_htp_get_counters(
    uint64_t* calls, uint64_t* executes, uint64_t* input_copies,
    uint64_t* input_copy_bytes, uint64_t* output_copies,
    uint64_t* output_copy_bytes, uint64_t* kv_output_staging,
    uint64_t* persistent_registrations, uint64_t* plane_reregistrations,
    uint64_t* rejected) {
  tq_decode_attention_htp_counters(
      calls, executes, input_copies, input_copy_bytes, output_copies,
      output_copy_bytes, kv_output_staging, persistent_registrations,
      plane_reregistrations, rejected);
}

extern "C" void tq_decode_attention_htp_sessions(uint64_t* sessions) {
  if (sessions != nullptr) *sessions = g_counters.sessions_created;
}

extern "C" void tq_decode_attention_htp_timings(
    uint64_t* execute_ns, uint64_t* input_copy_ns,
    uint64_t* transform_copy_ns, uint64_t* output_copy_ns, uint64_t* total_ns,
    uint64_t* mem_registration_ns) {
  if (execute_ns != nullptr) *execute_ns = g_counters.execute_ns;
  if (input_copy_ns != nullptr) *input_copy_ns = g_counters.input_copy_ns;
  if (output_copy_ns != nullptr) *output_copy_ns = g_counters.output_copy_ns;
  if (transform_copy_ns != nullptr)
    *transform_copy_ns = g_counters.transform_copy_ns;
  if (total_ns != nullptr) *total_ns = g_counters.attention_total_ns;
  if (mem_registration_ns != nullptr)
    *mem_registration_ns = g_counters.mem_registration_ns;
}

extern "C" void tq_decode_attention_htp_get_timings(
    uint64_t* execute_ns, uint64_t* input_copy_ns,
    uint64_t* transform_copy_ns, uint64_t* output_copy_ns, uint64_t* total_ns,
    uint64_t* mem_registration_ns) {
  tq_decode_attention_htp_timings(execute_ns, input_copy_ns,
                                  transform_copy_ns, output_copy_ns, total_ns,
                                  mem_registration_ns);
}

extern "C" void tq_decode_attention_htp_profile(
    uint64_t output[kProfileWords]) {
  if (output == nullptr) return;
  std::copy(g_profile.begin(), g_profile.end(), output);
}

extern "C" void tq_decode_attention_htp_get_profile(
    uint64_t output[kProfileWords]) {
  tq_decode_attention_htp_profile(output);
}

extern "C" uint32_t tq_decode_attention_htp_sequence_bucket_count(void) {
  uint64_t count = 0;
  for (const SequenceBucket& bucket : g_sequence_buckets) {
    if (bucket.calls != 0) ++count;
  }
  return count > std::numeric_limits<uint32_t>::max()
             ? std::numeric_limits<uint32_t>::max()
             : static_cast<uint32_t>(count);
}

extern "C" uint32_t tq_decode_attention_htp_sequence_bucket(
    uint32_t bucket_index, uint32_t* sequence_length, uint64_t* calls,
    uint64_t* execute_ns, uint64_t* total_ns,
    uint64_t profile[kProfileWords]) {
  uint32_t current = 0;
  for (size_t index = 0; index < g_sequence_buckets.size(); ++index) {
    const SequenceBucket& bucket = g_sequence_buckets[index];
    if (bucket.calls == 0) continue;
    if (current++ != bucket_index) continue;
    if (index > std::numeric_limits<uint32_t>::max()) {
      return TQ_STATUS_EXECUTION_ERROR;
    }
    if (sequence_length != nullptr)
      *sequence_length = static_cast<uint32_t>(index);
    if (calls != nullptr) *calls = bucket.calls;
    if (execute_ns != nullptr) *execute_ns = bucket.execute_ns;
    if (total_ns != nullptr) *total_ns = bucket.total_ns;
    if (profile != nullptr) {
      std::copy(bucket.profile.begin(), bucket.profile.end(), profile);
    }
    return TQ_STATUS_OK;
  }
  return TQ_STATUS_INVALID_ARGUMENT;
}

extern "C" void tq_decode_attention_htp_reset_counters(void) {
  g_counters = Counters{};
  g_profile.fill(0);
  std::fill(g_sequence_buckets.begin(), g_sequence_buckets.end(),
            SequenceBucket{});
#ifdef TQ_DECODE_ATTENTION_FAULT_INJECTION
  g_fault_successful_graph_executes = 0;
#endif
}

extern "C" void tq_decode_attention_htp_shutdown(void) {
  try {
    g_config.configured = false;
    // Borrower-owned memhandles/contexts must be gone before the owner lease
    // is released.  The release may complete a previously deferred append
    // shutdown, so no borrowed QNN pointer is touched after it succeeds.
    g_sessions.clear();
    std::array<char, 512> release_error{};
    if (release_shared_runtime_lease(release_error.data(),
                                     release_error.size())) {
      g_config = Config{};
    }
    // On an unexpected bad/double-release result, retain the lease identity
    // with configured=false.  A second shutdown can retry; discarding it would
    // let the owner tear down behind a live borrower.
  } catch (...) {
    // C ABI: never propagate teardown exceptions.
  }
  if (g_rpc_library != nullptr) {
    dlclose(g_rpc_library);
    g_rpc_library = nullptr;
    g_rpc_alloc = nullptr;
    g_rpc_free = nullptr;
    g_rpc_to_fd = nullptr;
  }
}
