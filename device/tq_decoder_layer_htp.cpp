// One graphExecute per full decoder layer, with persistent rpcmem bindings.
#include "tq_decoder_layer_api.h"
#include "tq_graph_residency.h"
#include "tq_mem_registration.h"

#include "HTP/QnnHtpMem.h"
#include "QnnContext.h"
#include "QnnInterface.h"
#include "QnnMem.h"
#include "QnnProfile.h"
#include "QnnTensor.h"
#include "System/QnnSystemInterface.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
// CURRENT_PACKED v1 LayerState: uint32 committed_tokens at byte 0,
// uint32 reserved, uint64 generation, then 48 reserved bytes.
constexpr uint64_t kLayerMetadataBytes = 64;
constexpr uint64_t kCacheHeaderBytes = 256;
constexpr uint32_t kLayersPerShard = 4;
using RpcAlloc = void* (*)(int, uint32_t, int);
using RpcFree = void (*)(void*);
using RpcFd = int (*)(void*);
using SystemProviders = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***,
                                              uint32_t*);

struct Configuration {
  QNN_INTERFACE_VER_TYPE qnn{};
  QNN_SYSTEM_INTERFACE_VER_TYPE system{};
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  void* system_library = nullptr;
  void* rpc_library = nullptr;
  RpcAlloc rpc_alloc = nullptr;
  RpcFree rpc_free = nullptr;
  RpcFd rpc_fd = nullptr;
  // Opt-in diagnostic only; zero leaves the production execution unprofiled.
  QnnProfile_Level_t profile_level = 0;
  bool configured = false;
  bool split = false;
};
Configuration g_config;
TqDecoderLayerCounters g_counters{};

// Prepare-only diagnostics survive a lost ADB process and cannot turn a
// missing /proc measurement into an inference failure.
void prepare_diagnostic(uint32_t layer, const char* phase) noexcept {
  char rss[32] = "unknown";
  char hwm[32] = "unknown";
  if (FILE* status = std::fopen("/proc/self/status", "r")) {
    char line[256]{};
    while (std::fgets(line, sizeof(line), status) != nullptr) {
      unsigned long long value = 0;
      if (std::sscanf(line, "VmRSS: %llu", &value) == 1)
        std::snprintf(rss, sizeof(rss), "%llu", value);
      else if (std::sscanf(line, "VmHWM: %llu", &value) == 1)
        std::snprintf(hwm, sizeof(hwm), "%llu", value);
    }
    (void)std::fclose(status);
  }
  std::fprintf(stderr,
               "DECODER_LAYER_PREPARE context=%u layer=%u phase=%s "
               "persistent_mem_registrations=%llu rss_kb=%s hwm_kb=%s\n",
               layer / kLayersPerShard, layer, phase,
               static_cast<unsigned long long>(g_counters.persistent_mem_registrations),
               rss, hwm);
  (void)std::fflush(stderr);
}

uint64_t elapsed(Clock::time_point start) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
          .count());
}

void error_text(char* output, uint64_t capacity, const std::string& message) {
  if (output == nullptr || capacity == 0) return;
  const auto size = static_cast<size_t>(
      std::min<uint64_t>(capacity - 1, message.size()));
  std::memcpy(output, message.data(), size);
  output[size] = '\0';
}

uint32_t reject(char* output, uint64_t capacity, const std::string& message,
                uint32_t status = TQ_STATUS_INVALID_ARGUMENT) {
  ++g_counters.rejected_calls;
  error_text(output, capacity, message);
  return status;
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void check(Qnn_ErrorHandle_t status, const char* operation) {
  require(status == QNN_SUCCESS,
          std::string(operation) + " failed rc=" +
              std::to_string(static_cast<unsigned long long>(status)));
}

QnnProfile_Level_t profile_level_from_environment() {
  const char* level = std::getenv("TQ_DECODER_LAYER_PROFILE");
  if (level == nullptr) return 0;
  if (std::strcmp(level, "basic") == 0) return QNN_PROFILE_LEVEL_BASIC;
  if (std::strcmp(level, "detailed") == 0) return QNN_PROFILE_LEVEL_DETAILED;
  throw std::runtime_error("TQ_DECODER_LAYER_PROFILE must be basic or detailed, or unset");
}

// Identifiers are SDK-owned, NUL-terminated byte strings. Escape non-ASCII
// bytes too so an unexpected identifier cannot inject a log line or invalid
// JSON. Do not silently truncate evidence when a diagnostic limit is exceeded.
std::string profile_json_string(const char* identifier) {
  if (identifier == nullptr) return "null";
  constexpr size_t kMaximumIdentifierBytes = 1024;
  const size_t length = strnlen(identifier, kMaximumIdentifierBytes + 1);
  require(length <= kMaximumIdentifierBytes, "decoder-layer profile identifier exceeds limit");
  std::string output = "\"";
  constexpr char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < length; ++i) {
    const auto value = static_cast<unsigned char>(identifier[i]);
    if (value == '\"' || value == '\\') {
      output += '\\';
      output += static_cast<char>(value);
    } else if (value < 0x20 || value >= 0x7f) {
      output += "\\u00";
      output += hex[value >> 4];
      output += hex[value & 15];
    } else {
      output += static_cast<char>(value);
    }
  }
  output += '\"';
  return output;
}

struct ExecuteProfile {
  Qnn_ProfileHandle_t handle = nullptr;
  ExecuteProfile() = default;
  ExecuteProfile(const ExecuteProfile&) = delete;
  ExecuteProfile& operator=(const ExecuteProfile&) = delete;
  ~ExecuteProfile() {
    if (handle != nullptr) {
      const auto status = g_config.qnn.profileFree(handle);
      if (status != QNN_SUCCESS)
        std::fprintf(stderr, "DECODER_LAYER_PROFILE_ERROR operation=profileFree rc=%llu\n",
                     static_cast<unsigned long long>(status));
    }
  }
  void create() {
    if (g_config.profile_level == 0) return;
    require(g_config.qnn.profileCreate != nullptr && g_config.qnn.profileFree != nullptr &&
                g_config.qnn.profileGetEvents != nullptr &&
                g_config.qnn.profileGetSubEvents != nullptr &&
                g_config.qnn.profileGetEventData != nullptr,
            "decoder-layer profiling requested but QNN profile APIs are unavailable");
    // Separate from the constructor so a failed create returning a non-null
    // handle still has a live RAII owner during stack unwinding.
    check(g_config.qnn.profileCreate(g_config.backend, g_config.profile_level, &handle),
          "decoder-layer profileCreate");
    require(handle != nullptr, "decoder-layer profileCreate returned null");
  }
  void close() {
    if (handle == nullptr) return;
    const auto released = handle;
    // A backend error does not prove the handle remains valid. Never retry a
    // free during unwinding and risk a double release of SDK-owned storage.
    handle = nullptr;
    check(g_config.qnn.profileFree(released), "decoder-layer profileFree");
  }
};

struct ProfileEvents {
  static constexpr uint32_t kMaximumEvents = 16384;
  static constexpr uint32_t kMaximumDepth = 32;
  static constexpr size_t kMaximumOutputBytes = 16 * 1024 * 1024;
  uint32_t layer;
  uint32_t position;
  uint32_t rows;
  uint32_t count = 0;
  size_t output_bytes = 0;
  std::set<QnnProfile_EventId_t> ancestors;

  void visit(QnnProfile_EventId_t id, const std::string& parent, uint32_t depth) {
    require(depth <= kMaximumDepth && count < kMaximumEvents,
            "decoder-layer profile event tree exceeds diagnostic limits");
    require(ancestors.insert(id).second, "decoder-layer profile event tree contains a cycle");
    ++count;
    QnnProfile_EventData_t event = QNN_PROFILE_EVENT_DATA_INIT;
    check(g_config.qnn.profileGetEventData(id, &event), "decoder-layer profileGetEventData");
    const std::string record = "DECODER_LAYER_PROFILE_EVENT {\"layer\":" +
        std::to_string(layer) + ",\"position\":" + std::to_string(position) +
        ",\"rows\":" + std::to_string(rows) + ",\"id\":" + std::to_string(id) +
        ",\"parent\":" + parent + ",\"depth\":" + std::to_string(depth) +
        ",\"type\":" + std::to_string(event.type) + ",\"unit\":" +
        std::to_string(event.unit) + ",\"value\":" + std::to_string(event.value) +
        ",\"identifier\":" + profile_json_string(event.identifier) + "}\n";
    require(record.size() <= kMaximumOutputBytes - output_bytes,
            "decoder-layer profile output exceeds diagnostic byte limit");
    output_bytes += record.size();
    require(std::fwrite(record.data(), 1, record.size(), stderr) == record.size(),
            "decoder-layer profile event log write failed");
    const QnnProfile_EventId_t* children = nullptr;
    uint32_t children_count = 0;
    check(g_config.qnn.profileGetSubEvents(id, &children, &children_count),
          "decoder-layer profileGetSubEvents");
    require(children_count <= kMaximumEvents - count &&
                (children_count == 0 || children != nullptr),
            "decoder-layer profile child event list is invalid or excessive");
    // The SDK owns event lists through profileFree; recursive reads do not
    // mutate or release their storage.
    for (uint32_t i = 0; i < children_count; ++i)
      visit(children[i], std::to_string(id), depth + 1);
    ancestors.erase(id);
  }
};

void collect_profile(const ExecuteProfile& profile, uint32_t layer, uint32_t position,
                     uint32_t rows) {
  if (profile.handle == nullptr) return;
  const auto start = Clock::now();
  const QnnProfile_EventId_t* ids = nullptr;
  uint32_t count = 0;
  check(g_config.qnn.profileGetEvents(profile.handle, &ids, &count),
        "decoder-layer profileGetEvents");
  require(count != 0 && count <= ProfileEvents::kMaximumEvents && ids != nullptr,
          "decoder-layer profile root event list is empty, invalid, or excessive");
  ProfileEvents events{layer, position, rows, 0, 0, {}};
  for (uint32_t i = 0; i < count; ++i) events.visit(ids[i], "null", 0);
  require(std::fprintf(stderr,
                       "DECODER_LAYER_PROFILE_SUMMARY layer=%u position=%u rows=%u "
                       "events=%u collection_ns=%llu complete=1\n",
                       layer, position, rows, events.count,
                       static_cast<unsigned long long>(elapsed(start))) >= 0 &&
              std::fflush(stderr) == 0,
          "decoder-layer profile summary log write failed");
}

uint64_t product(uint64_t a, uint64_t b) {
  require(a == 0 || b <= std::numeric_limits<uint64_t>::max() / a,
          "decoder-layer tensor size overflow");
  return a * b;
}

bool inside(uint64_t total, uint64_t offset, uint64_t bytes) {
  return offset <= total && bytes <= total - offset;
}

Qnn_DataType_t dtype(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.dataType
                                               : tensor.v2.dataType;
}
uint32_t rank(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.rank
                                               : tensor.v2.rank;
}
uint32_t* dimensions(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.dimensions
                                               : tensor.v2.dimensions;
}
const char* tensor_name(const Qnn_Tensor_t& tensor) {
  return tensor.version == QNN_TENSOR_VERSION_1 ? tensor.v1.name
                                               : tensor.v2.name;
}

void bind_handle(Qnn_Tensor_t* tensor, Qnn_MemHandle_t handle) {
  if (tensor->version == QNN_TENSOR_VERSION_1) {
    tensor->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor->v1.memHandle = handle;
  } else {
    tensor->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor->v2.memHandle = handle;
  }
}

struct RpcBuffer {
  uint8_t* data = nullptr;
  uint64_t bytes = 0;
  RpcBuffer() = default;
  RpcBuffer(const RpcBuffer&) = delete;
  RpcBuffer& operator=(const RpcBuffer&) = delete;
  ~RpcBuffer() { clear(); }
  void clear() {
    if (data != nullptr && g_config.rpc_free != nullptr)
      g_config.rpc_free(data);
    data = nullptr;
    bytes = 0;
  }
  void allocate(uint64_t size) {
    require(size != 0 &&
                size <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
            "invalid decoder-layer rpcmem allocation size");
    data = static_cast<uint8_t*>(
        g_config.rpc_alloc(25, 1, static_cast<int>(size)));
    require(data != nullptr, "decoder-layer rpcmem_alloc failed");
    bytes = size;
    std::memset(data, 0, static_cast<size_t>(size));
    require(g_config.rpc_fd(data) >= 0,
            "decoder-layer rpcmem allocation has no fd");
  }
};

struct GraphIo {
  uint32_t input_count = 0;
  Qnn_Tensor_t* inputs = nullptr;
  uint32_t output_count = 0;
  Qnn_Tensor_t* outputs = nullptr;
};

using RegistrationKey =
    std::tuple<int, uint64_t, uint64_t, Qnn_DataType_t, std::vector<uint32_t>>;

// One owner per serialized context. Its metadata backs all tensor name/dimension
// pointers in the four borrowed layer graphs; it outlives those layers/handles.
struct Shard {
  void* binary = MAP_FAILED;
  uint64_t binary_bytes = 0;
  QnnSystemContext_Handle_t metadata = nullptr;
  Qnn_ContextHandle_t context = nullptr;
  std::map<std::string, GraphIo> graphs;
  std::map<RegistrationKey, Qnn_MemHandle_t> handles;
  std::vector<std::string> retention_names;
  std::vector<const char*> retention_order;
  Shard() = default;
  Shard(const Shard&) = delete;
  Shard& operator=(const Shard&) = delete;
  ~Shard() {
    for (const auto& entry : handles) {
      const auto handle = entry.second;
      if (handle != nullptr && g_config.qnn.memDeRegister != nullptr)
        (void)g_config.qnn.memDeRegister(&handle, 1);
    }
    if (context != nullptr && g_config.qnn.contextFree != nullptr)
      (void)g_config.qnn.contextFree(context, nullptr);
    if (metadata != nullptr && g_config.system.systemContextFree != nullptr)
      (void)g_config.system.systemContextFree(metadata);
    if (binary != MAP_FAILED)
      (void)munmap(binary, static_cast<size_t>(binary_bytes));
  }
};

struct Layer {
  Shard* shard = nullptr;  // owns every shared and layer-specific memhandle
  Qnn_ContextHandle_t context = nullptr;  // borrowed from Session::shards
  Qnn_GraphHandle_t graph = nullptr;
  std::vector<Qnn_Tensor_t> inputs;
  std::vector<Qnn_Tensor_t> outputs;
  std::vector<std::vector<Qnn_Tensor_t>> slot_outputs;
  bool rolling_slots = false;
  bool rolling_slot_valid = false;
  uint32_t rolling_position = 0;
  std::vector<Qnn_Tensor_t> rolling_outputs;
  // Ephemeral current slots are never inserted into Shard::handles. Layers
  // are destroyed before shards, so every handle dies before its context.
  std::vector<Qnn_MemHandle_t> slot_handles;
  std::map<std::string, TqDecoderResidentTensor> views;
  bool output_valid = false;
  bool defer_registrations = false;
  std::vector<tqmem::Item> pending_descriptors;
  std::vector<Qnn_Tensor_t*> pending_tensors;
  std::vector<Qnn_MemHandle_t*> pending_handles;
  Layer() = default;
  Layer(const Layer&) = delete;
  Layer& operator=(const Layer&) = delete;
  Qnn_ErrorHandle_t release_slot_handles() noexcept {
    rolling_slot_valid = false;
    if (tqmem::batched) {
      // Transfer ownership before the API call without allocating. Compact
      // partial-registration NULL entries in place: QNN receives valid handles
      // only, and neither a reported error nor unwinding can double-free them.
      std::vector<Qnn_MemHandle_t> released;
      released.swap(slot_handles);
      uint32_t count = 0;
      for (const auto handle : released)
        if (handle != nullptr) released[count++] = handle;
      if (count == 0) return QNN_SUCCESS;
      const auto start = Clock::now();
      const auto status = g_config.qnn.memDeRegister(released.data(), count);
      g_counters.slot_deregistration_ns += elapsed(start);
      g_counters.slot_live_handles -= count;
      g_counters.slot_deregistrations += count;
      return status;
    }
    Qnn_ErrorHandle_t result = QNN_SUCCESS;
    for (auto& handle : slot_handles) {
      if (handle == nullptr) continue;
      const auto released = handle;
      handle = nullptr;
      const auto start = Clock::now();
      const auto status = g_config.qnn.memDeRegister(&released, 1);
      g_counters.slot_deregistration_ns += elapsed(start);
      // QnnMem_deRegister promises all valid handles are deregistered even
      // on failure. Invalidate ownership before checking, never double-free.
      --g_counters.slot_live_handles;
      ++g_counters.slot_deregistrations;
      if (status != QNN_SUCCESS) result = status;
    }
    slot_handles.clear();
    return result;
  }
  ~Layer() { (void)release_slot_handles(); }
};

struct Session {
  uint32_t rows = 0;
  uint32_t first_position = 0, slot_count = 0;
  uint32_t next_layer = 0;
  uint32_t active_position = 0;
  TqDecoderWorkspaceDescriptor workspace{};
  TqKvBufferDescriptor kv{};
  RpcBuffer control;
  RpcBuffer debug_residual;
  // Reverse destruction drops borrowed layer tensors, then each shard releases
  // its unique memhandles/context before adapter-owned rpcmem buffers.
  std::vector<std::unique_ptr<Shard>> shards;
  std::vector<std::unique_ptr<Layer>> layers;
};
std::map<uint32_t, std::unique_ptr<Session>> g_sessions;
Session* g_session = nullptr;

const QnnSystemContext_GraphInfo_t* binary_graphs(
    const QnnSystemContext_BinaryInfo_t& info, uint32_t* count) {
  if (info.version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
    *count = info.contextBinaryInfoV1.numGraphs;
    return info.contextBinaryInfoV1.graphs;
  }
  if (info.version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
    *count = info.contextBinaryInfoV2.numGraphs;
    return info.contextBinaryInfoV2.graphs;
  }
  if (info.version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
    *count = info.contextBinaryInfoV3.numGraphs;
    return info.contextBinaryInfoV3.graphs;
  }
  throw std::runtime_error("unsupported decoder-layer binary metadata version");
}

const char* graph_info(const QnnSystemContext_GraphInfo_t& graph,
                       uint32_t* input_count, Qnn_Tensor_t** inputs,
                       uint32_t* output_count, Qnn_Tensor_t** outputs) {
#define TQ_LAYER_GRAPH_INFO(V)                                              \
  if (graph.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_##V) {          \
    *input_count = graph.graphInfoV##V.numGraphInputs;                       \
    *inputs = graph.graphInfoV##V.graphInputs;                               \
    *output_count = graph.graphInfoV##V.numGraphOutputs;                     \
    *outputs = graph.graphInfoV##V.graphOutputs;                             \
    return graph.graphInfoV##V.graphName;                                    \
  }
  TQ_LAYER_GRAPH_INFO(1)
  TQ_LAYER_GRAPH_INFO(2)
  TQ_LAYER_GRAPH_INFO(3)
#undef TQ_LAYER_GRAPH_INFO
  throw std::runtime_error("unsupported decoder-layer graph metadata version");
}

void tensor_check(const Qnn_Tensor_t& tensor, Qnn_DataType_t type,
                  const std::vector<uint32_t>& expected) {
  require(tensor.version == QNN_TENSOR_VERSION_1 ||
              tensor.version == QNN_TENSOR_VERSION_2,
          "unsupported decoder-layer tensor version");
  require(dtype(tensor) == type && rank(tensor) == expected.size() &&
              dimensions(tensor) != nullptr,
          "decoder-layer tensor type/rank mismatch");
  for (size_t i = 0; i < expected.size(); ++i)
    require(dimensions(tensor)[i] == expected[i],
            "decoder-layer tensor dimension mismatch");
}

void flush_registrations(Layer* layer) {
  if (layer->pending_descriptors.empty()) return;
  const auto start = Clock::now();
  const auto handles = tqmem::register_batch(g_config.qnn, layer->context, layer->pending_descriptors);
  g_counters.mem_registration_ns += elapsed(start);
  for (size_t i = 0; i < handles.size(); ++i) {
    *layer->pending_handles[i] = handles[i];
    bind_handle(layer->pending_tensors[i], handles[i]);
  }
  g_counters.persistent_mem_registrations += handles.size();
  layer->pending_descriptors.clear(); layer->pending_tensors.clear(); layer->pending_handles.clear();
}

void register_tensor(Layer* layer, Qnn_Tensor_t* tensor, uint8_t* allocation,
                     uint64_t total, uint64_t offset, uint64_t bytes) {
  require(allocation != nullptr && inside(total, offset, bytes),
          "decoder-layer registered tensor exceeds its allocation");
  const int fd = g_config.rpc_fd(allocation);
  require(fd >= 0, "decoder-layer requires rpcmem workspace and KV storage");
  require(layer->shard != nullptr && layer->context == layer->shard->context &&
              rank(*tensor) != 0 && dimensions(*tensor) != nullptr,
          "decoder-layer tensor has no valid owning context or shape");
  RegistrationKey key{fd, offset, bytes, dtype(*tensor),
                      std::vector<uint32_t>(dimensions(*tensor),
                                            dimensions(*tensor) + rank(*tensor))};
  // QNN rejects re-registering a shared workspace region in the same context.
  // Match the complete memory contract, never reuse across separate shards.
  const auto registration = layer->shard->handles.emplace(std::move(key), nullptr);
  auto& handle = registration.first->second;
  if (!registration.second) {
    require(handle != nullptr, "decoder-layer shared memhandle is not registered");
    bind_handle(tensor, handle);
    return;
  }
  if (layer->defer_registrations) {
    layer->pending_descriptors.push_back({fd, total, offset, rank(*tensor), dimensions(*tensor), dtype(*tensor)});
    layer->pending_tensors.push_back(tensor);
    layer->pending_handles.push_back(&handle);
    if (layer->pending_descriptors.size() == 256) flush_registrations(layer);
    return;
  }
  QnnMemHtp_Descriptor_t htp{};
  htp.type = QNN_HTP_MEM_SHARED_BUFFER;
  htp.size = total;
  htp.sharedBufferConfig.fd = fd;
  htp.sharedBufferConfig.offset = offset;
  Qnn_MemDescriptor_t descriptor{};
  descriptor.memShape.numDim = rank(*tensor);
  descriptor.memShape.dimSize = dimensions(*tensor);
  descriptor.dataType = dtype(*tensor);
  descriptor.memType = QNN_MEM_TYPE_CUSTOM;
  descriptor.customInfo = &htp;
  const auto start = Clock::now();
  const auto status =
      g_config.qnn.memRegister(layer->context, &descriptor, 1, &handle);
  g_counters.mem_registration_ns += elapsed(start);
  check(status, "decoder-layer memRegister");
  require(handle != nullptr, "decoder-layer memRegister returned null");
  bind_handle(tensor, handle);
  ++g_counters.persistent_mem_registrations;
}

void bind_workspace(Session* session, Layer* layer, Qnn_Tensor_t* tensor,
                    const TqDecoderResidentTensor& view,
                    const std::vector<uint32_t>& shape, uint32_t type,
                    bool output) {
  const uint64_t element_bytes = type == TQ_DECODER_TENSOR_FLOAT32 ? 4 : 2;
  uint64_t elements = 1;
  for (auto dim : shape) elements = product(elements, dim);
  const uint64_t bytes = product(elements, element_bytes);
  require(view.data_type == type && view.bytes == bytes &&
              view.element_count == elements &&
              inside(session->workspace.allocation_bytes, view.offset, bytes) &&
              view.data == session->workspace.allocation_base + view.offset,
          "decoder-layer workspace tensor is malformed");
  tensor_check(*tensor, type == TQ_DECODER_TENSOR_FLOAT32
                            ? QNN_DATATYPE_FLOAT_32
                            : QNN_DATATYPE_FLOAT_16,
               shape);
  register_tensor(layer, tensor, session->workspace.allocation_base,
                  session->workspace.allocation_bytes, view.offset, bytes);
  if (output) layer->views.emplace(tensor_name(*tensor), view);
}

void packed_identity_quantization(const Qnn_Tensor_t& tensor) {
  const auto& quant = tensor.version == QNN_TENSOR_VERSION_1
                          ? tensor.v1.quantizeParams : tensor.v2.quantizeParams;
  require(quant.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
              quant.scaleOffsetEncoding.scale == 1.0f &&
              quant.scaleOffsetEncoding.offset == 0,
          "decoder-layer packed KV requires identity quantization");
}

struct KvSlot { bool value = false; bool norm = false; uint32_t head = 0; };

bool current_slot_name(const std::string& name, KvSlot* slot) {
  const char* prefixes[] = {"current_packed_k_h", "current_packed_v_h",
                             "current_norm_k_h", "current_norm_v_h"};
  for (size_t i = 0; i < 4; ++i) {
    const std::string prefix = prefixes[i];
    if (name.rfind(prefix, 0) != 0) continue;
    require(name.size() == prefix.size() + 3,
            "decoder-layer current output must have a three-digit head suffix");
    uint32_t head = 0;
    for (size_t digit = prefix.size(); digit < name.size(); ++digit) {
      require(name[digit] >= '0' && name[digit] <= '9',
              "decoder-layer current output has an invalid head suffix");
      head = head * 10 + static_cast<uint32_t>(name[digit] - '0');
    }
    *slot = KvSlot{i % 2 != 0, i >= 2, head};
    return true;
  }
  return false;
}

void bind_past_plane(Session* session, Layer* layer, uint32_t index,
                      Qnn_Tensor_t* tensor, bool value, bool norm) {
  const auto& kv = session->kv;
  const uint64_t plane = norm ? (value ? kv.v_metadata_offset : kv.k_metadata_offset)
                              : (value ? kv.packed_v_offset : kv.packed_k_offset);
  const uint64_t stride = norm ? kv.metadata_layer_stride : kv.packed_layer_stride;
  tensor_check(*tensor, norm ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_UFIXED_POINT_8,
               {1, kv.num_kv_heads, kv.max_tokens, norm ? 1U : kv.head_dim / 2});
  if (!norm) packed_identity_quantization(*tensor);
  register_tensor(layer, tensor, kv.allocation_base, kv.allocation_bytes,
                  plane + index * stride, stride);
}

struct SlotMemory { uint64_t offset; uint64_t bytes; };

SlotMemory current_slot_memory(Session* session, uint32_t index,
                               uint32_t position, Qnn_Tensor_t* tensor,
                               const KvSlot& slot) {
  const auto& kv = session->kv;
  require(slot.head < kv.num_kv_heads && position <= kv.max_tokens &&
              session->rows <= kv.max_tokens - position,
          "decoder-layer current output slot exceeds cache geometry");
  const uint64_t plane = slot.norm
      ? (slot.value ? kv.v_metadata_offset : kv.k_metadata_offset)
      : (slot.value ? kv.packed_v_offset : kv.packed_k_offset);
  const uint64_t layer_stride = slot.norm ? kv.metadata_layer_stride : kv.packed_layer_stride;
  const uint64_t head_stride = slot.norm ? kv.metadata_head_stride : kv.packed_head_stride;
  const uint64_t token_bytes = slot.norm ? kv.metadata_token_bytes : kv.packed_token_bytes;
  tensor_check(*tensor, slot.norm ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_UFIXED_POINT_8,
               {1, 1, session->rows, slot.norm ? 1U : kv.head_dim / 2});
  if (!slot.norm) packed_identity_quantization(*tensor);
  const uint64_t offset = plane + index * layer_stride + slot.head * head_stride +
                          position * token_bytes;
  const uint64_t bytes = session->rows * token_bytes;
  require(kv.allocation_base != nullptr && inside(kv.allocation_bytes, offset, bytes),
          "decoder-layer current slot exceeds its allocation");
  return {offset, bytes};
}

void bind_current_slot(Session* session, Layer* layer, uint32_t index,
                        uint32_t position, Qnn_Tensor_t* tensor, const KvSlot& slot) {
  const auto memory = current_slot_memory(session, index, position, tensor, slot);
  const auto& kv = session->kv;
  register_tensor(layer, tensor, kv.allocation_base, kv.allocation_bytes,
                  memory.offset, memory.bytes);
}

void bind_rolling_slot(Session* session, Layer* layer, uint32_t index,
                        uint32_t position, bool invocation) {
  require(layer->rolling_slots && session->rows == 1,
          "rolling slots require an M=1 decoder session");
  if (layer->rolling_slot_valid && layer->rolling_position == position) return;
  // Complete the prior synchronous invocation before reusing its handle budget.
  // Any release/registration failure occurs before this invocation's graph.
  check(layer->release_slot_handles(), "decoder-layer rolling memDeRegister");
  layer->rolling_outputs = layer->outputs;
  std::vector<QnnMemHtp_Descriptor_t> custom;
  std::vector<Qnn_MemDescriptor_t> descriptors;
  std::vector<Qnn_Tensor_t*> tensors;
  const size_t count = static_cast<size_t>(session->kv.num_kv_heads) * 4;
  custom.reserve(count); descriptors.reserve(count); tensors.reserve(count);
  const int fd = g_config.rpc_fd(session->kv.allocation_base);
  require(fd >= 0, "decoder-layer rolling slots require rpcmem KV storage");
  for (auto& tensor : layer->rolling_outputs) {
    KvSlot slot;
    if (!current_slot_name(tensor_name(tensor), &slot)) continue;
    const auto memory = current_slot_memory(session, index, position, &tensor, slot);
    QnnMemHtp_Descriptor_t htp{};
    htp.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp.size = session->kv.allocation_bytes;
    htp.sharedBufferConfig = {fd, memory.offset};
    custom.push_back(htp);
    Qnn_MemDescriptor_t descriptor{};
    descriptor.memShape.numDim = rank(tensor);
    descriptor.memShape.dimSize = dimensions(tensor);
    descriptor.dataType = dtype(tensor);
    descriptor.memType = QNN_MEM_TYPE_CUSTOM;
    descriptors.push_back(descriptor);
    tensors.push_back(&tensor);
  }
  require(descriptors.size() == count && count > 0 && count <= 256,
          "decoder-layer rolling slot output count mismatch");
  for (size_t i = 0; i < count; ++i) descriptors[i].customInfo = &custom[i];
  // Allocate ownership slots before QNN can return a live handle. A partial
  // backend failure is cleaned even if it violates QNN's atomic-batch promise.
  layer->slot_handles.assign(count, nullptr);
  try {
    for (size_t offset = 0; offset < count;) {
      const uint32_t batch = tqmem::batched ? static_cast<uint32_t>(count) : 1U;
      if (tqmem::batched) ++tqmem::batch_calls;
      const auto start = Clock::now();
      const auto status = g_config.qnn.memRegister(layer->context,
          descriptors.data() + offset, batch, layer->slot_handles.data() + offset);
      const auto duration = elapsed(start);
      g_counters.mem_registration_ns += duration;
      g_counters.slot_registration_ns += duration;
      uint64_t adopted = 0;
      for (size_t i = offset; i < offset + batch; ++i) {
        if (layer->slot_handles[i] != nullptr) {
          ++adopted;
          bind_handle(tensors[i], layer->slot_handles[i]);
        }
      }
      g_counters.slot_live_handles += adopted;
      g_counters.slot_peak_handles = std::max(g_counters.slot_peak_handles,
                                               g_counters.slot_live_handles);
      g_counters.slot_registrations += adopted;
      g_counters.persistent_mem_registrations += adopted;
      if (invocation) g_counters.invocation_mem_registrations += adopted;
      check(status, "decoder-layer rolling memRegister");
      require(adopted == batch, "decoder-layer rolling memRegister returned null");
      if (tqmem::batched) tqmem::batch_handles += adopted;
      offset += batch;
    }
    layer->rolling_position = position;
    layer->rolling_slot_valid = true;
  } catch (...) {
    (void)layer->release_slot_handles();
    throw;
  }
}

void bind_io(Session* session, Layer* layer, uint32_t index) {
  layer->rolling_slots = session->rows == 1 && tqmem::slot_registration_rolling;
  const auto& w = session->workspace;
  const auto hidden_shape = std::vector<uint32_t>{1, 1, w.rows, w.hidden_size};
  const auto query_shape =
      std::vector<uint32_t>{1, w.rows, w.query_heads, w.head_dim};
  std::set<std::string> input_names;
  for (auto& tensor : layer->inputs) {
    require(tensor_name(tensor) != nullptr, "unnamed decoder-layer input");
    const std::string name = tensor_name(tensor);
    require(input_names.insert(name).second, "duplicate decoder-layer input");
    if (name == "hidden_in") {
      bind_workspace(session, layer, &tensor,
                     index % 2 == 0 ? w.hidden_a : w.hidden_b,
                     hidden_shape, TQ_DECODER_TENSOR_FLOAT32, false);
    } else if (name == "position" || name == "sequence_length") {
      tensor_check(tensor, QNN_DATATYPE_INT_32, {1, 1, 1, 1});
      register_tensor(layer, &tensor, session->control.data,
                      session->control.bytes, name == "position" ? 0 : 64, 4);
    } else if (name == "past_packed_k" || name == "past_packed_v" ||
               name == "past_norm_k" || name == "past_norm_v") {
      bind_past_plane(session, layer, index, &tensor,
                       name == "past_packed_v" || name == "past_norm_v",
                       name == "past_norm_k" || name == "past_norm_v");
    } else {
      throw std::runtime_error("unexpected decoder-layer input: " + name);
    }
  }
  require(input_names == std::set<std::string>{"hidden_in", "position", "sequence_length",
                                               "past_packed_k", "past_packed_v",
                                               "past_norm_k", "past_norm_v"},
          "decoder-layer graph lacks required inputs");
  std::set<std::string> output_names;
  for (auto& tensor : layer->outputs) {
    require(tensor_name(tensor) != nullptr, "unnamed decoder-layer output");
    const std::string name = tensor_name(tensor);
    require(output_names.insert(name).second, "duplicate decoder-layer output");
    KvSlot slot;
    if (current_slot_name(name, &slot)) {
      if (!layer->rolling_slots)
        bind_current_slot(session, layer, index, session->first_position, &tensor, slot);
      continue;
    }
    const TqDecoderResidentTensor* view = nullptr;
    auto shape = hidden_shape;
    uint32_t type = TQ_DECODER_TENSOR_FLOAT16;
    if (name == "hidden_out") {
      view = index % 2 == 0 ? &w.hidden_b : &w.hidden_a;
      type = TQ_DECODER_TENSOR_FLOAT32;
    } else if (name == "query" || name == "attention_context") {
      view = name == "query" ? &w.query : &w.attention_context;
      shape = query_shape;
      type = TQ_DECODER_TENSOR_FLOAT32;
    } else if (name == "key" || name == "value") {
      view = name == "key" ? &w.key : &w.value;
      shape = {1, w.rows, w.kv_heads, w.head_dim};
      type = TQ_DECODER_TENSOR_FLOAT32;
    } else if (name == "context_f16") {
      view = &w.attention_context_fp16;
      shape = query_shape;
    } else if (name == "attention_norm") view = &w.attention_norm;
    else if (name == "mlp_norm") view = &w.mlp_norm;
    else if (name == "gated") {
      view = &w.gated;
      shape = {1, 1, w.rows, w.intermediate_size};
    } else if (name == "q_proj" || name == "k_proj" || name == "v_proj") {
      view = name == "q_proj" ? &w.q_projection
                              : (name == "k_proj" ? &w.k_projection : &w.v_projection);
      shape = {w.rows, (name == "q_proj" ? w.query_heads : w.kv_heads) * w.head_dim};
    } else if (name == "o_proj" || name == "down_proj") {
      view = name == "o_proj" ? &w.attention_branch : &w.down;
      shape = {w.rows, w.hidden_size};
    } else if (name == "gate_proj" || name == "up_proj") {
      view = name == "gate_proj" ? &w.gate : &w.up;
      shape = {w.rows, w.intermediate_size};
    } else if (name == "residual") {
      if (session->debug_residual.data == nullptr)
        session->debug_residual.allocate(w.hidden_a.bytes);
      tensor_check(tensor, QNN_DATATYPE_FLOAT_32, hidden_shape);
      register_tensor(layer, &tensor, session->debug_residual.data,
                      session->debug_residual.bytes, 0, w.hidden_a.bytes);
      auto debug = w.hidden_a;
      debug.offset = 0;
      debug.data = session->debug_residual.data;
      layer->views.emplace(name, debug);
      continue;
    } else {
      throw std::runtime_error("unexpected decoder-layer output: " + name);
    }
    bind_workspace(session, layer, &tensor, *view, shape, type, true);
  }
  for (const char* name : {"hidden_out", "query", "attention_context"})
    require(output_names.count(name) == 1,
            std::string("decoder-layer graph lacks output: ") + name);
  for (const char* prefix : {"current_packed_k_h", "current_packed_v_h",
                              "current_norm_k_h", "current_norm_v_h"}) {
    for (uint32_t head = 0; head < session->kv.num_kv_heads; ++head) {
      char name[64]{};
      std::snprintf(name, sizeof(name), "%s%03u", prefix, head);
      require(output_names.count(name) == 1,
              std::string("decoder-layer graph lacks current output: ") + name);
    }
  }
  if (layer->rolling_slots) {
    bind_rolling_slot(session, layer, index, session->first_position, false);
    return;
  }
  const uint32_t slots = session->slot_count;
  layer->slot_outputs.reserve(slots);
  layer->slot_outputs.push_back(layer->outputs);
  layer->defer_registrations = tqmem::batched;
  for (uint32_t slot_index = 1; slot_index < slots; ++slot_index) {
    auto outputs = layer->outputs;
    for (auto& tensor : outputs) {
      KvSlot slot;
      if (current_slot_name(tensor_name(tensor), &slot))
        bind_current_slot(session, layer, index, session->first_position + slot_index * session->rows, &tensor, slot);
    }
    layer->slot_outputs.push_back(std::move(outputs));
  }
  flush_registrations(layer);
  layer->defer_registrations = false;
}

Shard* load_shard(Session* session, const std::string& directory,
                   uint32_t shard_index, uint32_t requested_layers) {
  if (shard_index < session->shards.size()) return session->shards[shard_index].get();
  require(shard_index == session->shards.size(), "decoder-layer shards must load in order");
  const uint32_t first_layer = shard_index * kLayersPerShard;
  char file_name[96]{};
  std::snprintf(file_name, sizeof(file_name), "decoder_layers_s%03u_r%u.SM8850.bin",
                shard_index, session->rows);
  const std::string path = directory + "/" + file_name;
  auto shard = std::make_unique<Shard>();
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  require(fd >= 0, "cannot open decoder-layer context: " + path);
  struct stat status{};
  if (fstat(fd, &status) != 0 || status.st_size <= 0) {
    (void)close(fd);
    throw std::runtime_error("invalid decoder-layer context file: " + path);
  }
  shard->binary_bytes = static_cast<uint64_t>(status.st_size);
  shard->binary = mmap(nullptr, static_cast<size_t>(shard->binary_bytes), PROT_READ,
                        MAP_PRIVATE, fd, 0);
  (void)close(fd);
  require(shard->binary != MAP_FAILED, "cannot mmap decoder-layer context: " + path);
  check(g_config.system.systemContextCreate(&shard->metadata),
        "decoder-layer systemContextCreate");
  const QnnSystemContext_BinaryInfo_t* info = nullptr;
  if (g_config.system.systemContextGetMetaData != nullptr) {
    check(g_config.system.systemContextGetMetaData(
              shard->metadata, shard->binary, shard->binary_bytes, &info),
          "decoder-layer systemContextGetMetaData");
  } else {
    Qnn_ContextBinarySize_t info_size = 0;
    check(g_config.system.systemContextGetBinaryInfo(
              shard->metadata, shard->binary, shard->binary_bytes, &info, &info_size),
          "decoder-layer systemContextGetBinaryInfo");
  }
  require(info != nullptr, "decoder-layer binary metadata is null");
  uint32_t graph_count = 0;
  const auto* graphs = binary_graphs(*info, &graph_count);
  const uint32_t required_graphs = std::min(kLayersPerShard, requested_layers - first_layer);
  const uint32_t available_graphs = std::min(kLayersPerShard, session->kv.num_layers - first_layer);
  require(graphs != nullptr && graph_count >= required_graphs && graph_count <= available_graphs,
          "decoder-layer shard graph count differs from requested layer prefix");
  for (uint32_t i = 0; i < graph_count; ++i) {
    GraphIo io;
    const char* name = graph_info(graphs[i], &io.input_count, &io.inputs,
                                  &io.output_count, &io.outputs);
    require(name != nullptr && io.input_count == 7 &&
                io.output_count >= session->kv.num_kv_heads * 4 + 3 &&
                io.inputs != nullptr && io.outputs != nullptr,
            "decoder-layer shard graph IO count is invalid");
    require(shard->graphs.emplace(name, io).second, "duplicate decoder-layer graph name in shard");
  }
  // A partial diagnostic may provide only its requested prefix, while a full
  // production prepare requires all four consecutive layer graphs per shard.
  for (uint32_t i = 0; i < graph_count; ++i) {
    char expected[96]{};
    std::snprintf(expected, sizeof(expected), "tq_decoder_layer_%sl%03u_r%u",
                  g_config.split ? "split_" : "", first_layer + i, session->rows);
    require(shard->graphs.count(expected) == 1,
            std::string("decoder-layer shard lacks expected graph: ") + expected);
  }
  QnnContext_Config_t memory = QNN_CONTEXT_CONFIG_INIT;
  memory.option = QNN_CONTEXT_CONFIG_MEMORY_LIMIT_HINT;
  // Nonzero enables switching; not a numeric resident-memory budget.
  memory.memoryLimitHint = 512;
  QnnContext_Config_t persistent = QNN_CONTEXT_CONFIG_INIT;
  persistent.option = QNN_CONTEXT_CONFIG_PERSISTENT_BINARY;
  persistent.isPersistentBinary = 1;
  auto& retention_names = shard->retention_names;
  for (const auto& graph : shard->graphs) retention_names.push_back(graph.first);
  shard->retention_order = tqresidency::select(retention_names, session->rows == 1, shard_index);
  const auto& retained = shard->retention_order;
  QnnContext_Config_t retention = QNN_CONTEXT_CONFIG_INIT;
  retention.option = QNN_CONTEXT_CONFIG_GRAPH_RETENTION_ORDER;
  retention.graphRetentionOrder = retained.data();
  const QnnContext_Config_t* configs[] = {
      &memory, &persistent, retained.size() > 1 ? &retention : nullptr, nullptr};
  prepare_diagnostic(first_layer, "before_context_create");
  const auto create_start = Clock::now();
  const auto create_status = g_config.qnn.contextCreateFromBinary(
      g_config.backend, g_config.device, configs, shard->binary,
      shard->binary_bytes, &shard->context, nullptr);
  const uint64_t create_ns = elapsed(create_start);
  if (g_config.profile_level != 0)
    std::fprintf(stderr,
                 "DECODER_LAYER_PROFILE_CONTEXT context=%u first_layer=%u "
                 "graph_count=%u create_ns=%llu status=%llu\n",
                 shard_index, first_layer, graph_count,
                 static_cast<unsigned long long>(create_ns),
                 static_cast<unsigned long long>(create_status));
  prepare_diagnostic(first_layer, "after_context_create");
  check(create_status, "decoder-layer contextCreateFromBinary");
  std::fprintf(stderr, "GRAPH_RETENTION owner=decoder shard=%u rows=%u requested_graphs=%zu\n",
               shard_index, session->rows, retained.size() - 1);
  require(shard->context != nullptr, "decoder-layer contextCreateFromBinary returned null");
  session->shards.push_back(std::move(shard));
  ++g_counters.contexts_loaded;
  return session->shards.back().get();
}

void load_layer(Session* session, const std::string& directory, uint32_t index,
                  uint32_t requested_layers) {
  Shard* shard = load_shard(session, directory, index / kLayersPerShard, requested_layers);
  char graph_name[96]{};
  std::snprintf(graph_name, sizeof(graph_name), "tq_decoder_layer_%sl%03u_r%u",
                g_config.split ? "split_" : "", index, session->rows);
  const auto found = shard->graphs.find(graph_name);
  require(found != shard->graphs.end(), "decoder-layer graph is absent from its shard");
  const GraphIo& io = found->second;
  auto layer = std::make_unique<Layer>();
  layer->shard = shard;
  layer->context = shard->context;
  layer->inputs.assign(io.inputs, io.inputs + io.input_count);
  layer->outputs.assign(io.outputs, io.outputs + io.output_count);
  check(g_config.qnn.graphRetrieve(layer->context, graph_name, &layer->graph),
        "decoder-layer graphRetrieve");
  require(layer->graph != nullptr, "decoder-layer graphRetrieve returned null");
  bind_io(session, layer.get(), index);
  prepare_diagnostic(index, "after_bind_io");
  (void)madvise(shard->binary, static_cast<size_t>(shard->binary_bytes), MADV_DONTNEED);
  session->layers.push_back(std::move(layer));
}

void validate_descriptors(uint32_t layers, uint32_t rows,
                          const TqDecoderWorkspaceDescriptor& w,
                          const TqKvBufferDescriptor& kv) {
  require(w.struct_version == TQ_DECODER_RESIDENT_API_VERSION &&
              w.struct_bytes >= sizeof(w) && w.allocation_base != nullptr &&
              w.allocation_identity != 0 && w.allocation_bytes != 0 &&
              w.rows == rows && rows != 0 && w.hidden_size != 0 &&
              w.intermediate_size != 0 && w.query_heads != 0 && w.kv_heads != 0 &&
              w.head_dim == 128 && w.query_heads % w.kv_heads == 0,
          "decoder-layer workspace descriptor is invalid");
  require(kv.struct_version == TQ_CUSTOM_OP_API_VERSION &&
              kv.encoding == TQ_KV_ENCODING_TURBOQUANT4 &&
              kv.semantics == TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED &&
              kv.allocation_identity != 0 && kv.allocation_base != nullptr &&
              kv.num_layers >= layers && layers != 0 &&
              kv.num_kv_heads == w.kv_heads && kv.head_dim == w.head_dim &&
              kv.max_tokens >= rows && kv.max_tokens % rows == 0 &&
              kv.num_kv_heads <= 999 && kv.packed_token_bytes == kv.head_dim / 2 &&
              kv.metadata_token_bytes == 2,
          "decoder-layer requires TQ4 CURRENT_PACKED KV geometry");
  require(kv.packed_head_stride == product(kv.max_tokens, kv.packed_token_bytes) &&
              kv.packed_layer_stride == product(kv.num_kv_heads, kv.packed_head_stride) &&
              kv.metadata_head_stride == product(kv.max_tokens, kv.metadata_token_bytes) &&
              kv.metadata_layer_stride == product(kv.num_kv_heads, kv.metadata_head_stride),
          "decoder-layer KV strides are inconsistent");
  const uint64_t packed_bytes = product(kv.num_layers, kv.packed_layer_stride);
  const uint64_t norm_bytes = product(kv.num_layers, kv.metadata_layer_stride);
  const uint64_t sequence_bytes = product(kv.num_layers, kLayerMetadataBytes);
  require(kv.header_metadata == kv.allocation_base &&
              kv.sequence_metadata_offset >= kCacheHeaderBytes &&
              inside(kv.allocation_bytes, kv.sequence_metadata_offset, sequence_bytes) &&
              kv.sequence_metadata == kv.allocation_base + kv.sequence_metadata_offset,
          "decoder-layer sequence metadata exceeds or disagrees with allocation");
  for (uint32_t layer = 0; layer < kv.num_layers; ++layer) {
    uint32_t committed = 0;
    std::memcpy(&committed, kv.sequence_metadata + layer * kLayerMetadataBytes,
                 sizeof(committed));
    require(committed <= kv.max_tokens,
            "decoder-layer committed sequence length exceeds capacity");
  }
  for (const auto offset : {kv.packed_k_offset, kv.packed_v_offset})
    require(inside(kv.allocation_bytes, offset, packed_bytes),
            "decoder-layer packed KV plane exceeds allocation");
  for (const auto offset : {kv.k_metadata_offset, kv.v_metadata_offset})
    require(inside(kv.allocation_bytes, offset, norm_bytes),
            "decoder-layer norm KV plane exceeds allocation");
  require(kv.packed_k_buffer == kv.allocation_base + kv.packed_k_offset &&
              kv.packed_v_buffer == kv.allocation_base + kv.packed_v_offset &&
              kv.k_metadata == kv.allocation_base + kv.k_metadata_offset &&
              kv.v_metadata == kv.allocation_base + kv.v_metadata_offset,
          "decoder-layer KV pointers disagree with offsets");
  const int workspace_fd = g_config.rpc_fd(w.allocation_base);
  const int kv_fd = g_config.rpc_fd(kv.allocation_base);
  require(workspace_fd >= 0 && kv_fd >= 0,
          "decoder-layer requires rpcmem workspace and KV allocations");
  const uintptr_t workspace_base = reinterpret_cast<uintptr_t>(w.allocation_base);
  const uintptr_t kv_base = reinterpret_cast<uintptr_t>(kv.allocation_base);
  require(w.allocation_bytes <= std::numeric_limits<uintptr_t>::max() - workspace_base &&
              kv.allocation_bytes <= std::numeric_limits<uintptr_t>::max() - kv_base &&
              (workspace_base + w.allocation_bytes <= kv_base ||
               kv_base + kv.allocation_bytes <= workspace_base) &&
              workspace_fd != kv_fd,
          "decoder-layer hidden workspace and KV must be separate, non-overlapping allocations");
  require(inside(w.allocation_bytes, w.hidden_a.offset, w.hidden_a.bytes) &&
              inside(w.allocation_bytes, w.hidden_b.offset, w.hidden_b.bytes) &&
              (w.hidden_a.offset + w.hidden_a.bytes <= w.hidden_b.offset ||
               w.hidden_b.offset + w.hidden_b.bytes <= w.hidden_a.offset),
          "decoder-layer FP32 hidden ping-pong regions must not overlap");
  struct Region { uint64_t offset; uint64_t bytes; };
  const Region planes[] = {{kv.packed_k_offset, packed_bytes},
                           {kv.packed_v_offset, packed_bytes},
                           {kv.k_metadata_offset, norm_bytes},
                           {kv.v_metadata_offset, norm_bytes},
                           {kv.sequence_metadata_offset, sequence_bytes},
                           {0, kCacheHeaderBytes}};
  for (size_t i = 0; i < 6; ++i)
    for (size_t j = i + 1; j < 6; ++j)
      require(planes[i].offset + planes[i].bytes <= planes[j].offset ||
                  planes[j].offset + planes[j].bytes <= planes[i].offset,
              "decoder-layer KV planes must not overlap");
}

void clear() {
  g_session = nullptr;
  g_sessions.clear();
  if (g_config.system_library != nullptr) dlclose(g_config.system_library);
  if (g_config.rpc_library != nullptr) dlclose(g_config.rpc_library);
  g_config = Configuration{};
}
}  // namespace

extern "C" uint32_t tq_decoder_layer_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    const char* system_library, char* error_message,
    uint64_t error_message_bytes) {
  error_text(error_message, error_message_bytes, "");
  if (g_config.configured || qnn_provider == nullptr || backend_handle == nullptr)
    return reject(error_message, error_message_bytes,
                  "decoder-layer runtime is invalid or already configured");
  try {
    const auto* provider = static_cast<const QnnInterface_t*>(qnn_provider);
    require(provider->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
                provider->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR,
            "incompatible decoder-layer QNN provider");
    g_config.qnn = provider->QNN_INTERFACE_VER_NAME;
    require(g_config.qnn.contextCreateFromBinary != nullptr &&
                g_config.qnn.contextFree != nullptr &&
                g_config.qnn.graphRetrieve != nullptr &&
                g_config.qnn.graphExecute != nullptr &&
                g_config.qnn.memRegister != nullptr &&
                g_config.qnn.memDeRegister != nullptr,
            "decoder-layer QNN provider lacks required APIs");
    g_config.backend = static_cast<Qnn_BackendHandle_t>(backend_handle);
    g_config.device = static_cast<Qnn_DeviceHandle_t>(device_handle);
    g_config.profile_level = profile_level_from_environment();
    if (g_config.profile_level != 0)
      require(g_config.qnn.profileCreate != nullptr && g_config.qnn.profileFree != nullptr &&
                  g_config.qnn.profileGetEvents != nullptr &&
                  g_config.qnn.profileGetSubEvents != nullptr &&
                  g_config.qnn.profileGetEventData != nullptr,
              "decoder-layer profiling requested but QNN profile APIs are unavailable");
    g_config.system_library = dlopen(
        system_library != nullptr && system_library[0] != '\0'
            ? system_library : "libQnnSystem.so",
        RTLD_NOW | RTLD_LOCAL);
    require(g_config.system_library != nullptr, "cannot load decoder-layer QNN System");
    auto get_providers = reinterpret_cast<SystemProviders>(
        dlsym(g_config.system_library, "QnnSystemInterface_getProviders"));
    require(get_providers != nullptr, "QNN System provider entry point is missing");
    const QnnSystemInterface_t** providers = nullptr;
    uint32_t count = 0;
    check(get_providers(&providers, &count), "decoder-layer System getProviders");
    bool found = false;
    for (uint32_t i = 0; providers != nullptr && i < count; ++i) {
      if (providers[i] != nullptr &&
          providers[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR &&
          providers[i]->systemApiVersion.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
        g_config.system = providers[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
        found = true;
        break;
      }
    }
    require(found && g_config.system.systemContextCreate != nullptr &&
                g_config.system.systemContextFree != nullptr &&
                (g_config.system.systemContextGetMetaData != nullptr ||
                 g_config.system.systemContextGetBinaryInfo != nullptr),
            "compatible QNN System metadata API is unavailable");
    g_config.rpc_library = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    require(g_config.rpc_library != nullptr, "cannot load decoder-layer rpcmem library");
    g_config.rpc_alloc = reinterpret_cast<RpcAlloc>(dlsym(g_config.rpc_library, "rpcmem_alloc"));
    g_config.rpc_free = reinterpret_cast<RpcFree>(dlsym(g_config.rpc_library, "rpcmem_free"));
    g_config.rpc_fd = reinterpret_cast<RpcFd>(dlsym(g_config.rpc_library, "rpcmem_to_fd"));
    require(g_config.rpc_alloc != nullptr && g_config.rpc_free != nullptr &&
                g_config.rpc_fd != nullptr, "decoder-layer rpcmem APIs unavailable");
    g_config.configured = true;
    ++g_counters.sessions_created;
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    clear();
    return reject(error_message, error_message_bytes, error.what(), TQ_STATUS_EXECUTION_ERROR);
  } catch (...) {
    clear();
    return reject(error_message, error_message_bytes,
                  "unknown decoder-layer configuration failure", TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_layer_htp_set_split(uint32_t split) {
  if (!g_config.configured || g_session != nullptr || split > 1)
    return TQ_STATUS_INVALID_ARGUMENT;
  g_config.split = split != 0;
  return TQ_STATUS_OK;
}

extern "C" uint32_t tq_decoder_layer_htp_prepare(
    const char* context_directory, uint32_t layers, uint32_t rows,
    const TqDecoderWorkspaceDescriptor* workspace,
    const TqKvBufferDescriptor* kv, char* error_message,
    uint64_t error_message_bytes) {
  return tq_decoder_layer_htp_prepare_positions(context_directory, layers, rows, 0,
      kv != nullptr && rows != 0 ? kv->max_tokens / rows : 0,
      workspace, kv, error_message, error_message_bytes);
}

extern "C" uint32_t tq_decoder_layer_htp_prepare_positions(
    const char* context_directory, uint32_t layers, uint32_t rows,
    uint32_t first_position, uint32_t slot_count,
    const TqDecoderWorkspaceDescriptor* workspace,
    const TqKvBufferDescriptor* kv, char* error_message,
    uint64_t error_message_bytes) {
  error_text(error_message, error_message_bytes, "");
  if (!g_config.configured || g_sessions.count(rows) != 0 || context_directory == nullptr ||
      context_directory[0] == '\0' || workspace == nullptr || kv == nullptr || rows == 0 ||
      slot_count == 0 || first_position % rows != 0 || first_position >= kv->max_tokens ||
      slot_count > (kv->max_tokens - first_position) / rows ||
      (g_session != nullptr && g_session->next_layer != 0))
    return reject(error_message, error_message_bytes,
                  "decoder-layer prepare requires configured, unprepared runtime and descriptors");
  try {
    validate_descriptors(layers, rows, *workspace, *kv);
    if (g_session != nullptr)
      require(g_session->kv.allocation_base == kv->allocation_base &&
                  g_session->kv.allocation_identity == kv->allocation_identity &&
                  g_session->kv.allocation_bytes == kv->allocation_bytes &&
                  g_session->kv.max_tokens == kv->max_tokens &&
                  g_session->kv.num_layers == kv->num_layers &&
                  g_session->kv.num_kv_heads == kv->num_kv_heads &&
                  g_session->kv.head_dim == kv->head_dim &&
                  g_session->kv.packed_k_offset == kv->packed_k_offset &&
                  g_session->kv.packed_v_offset == kv->packed_v_offset &&
                  g_session->kv.k_metadata_offset == kv->k_metadata_offset &&
                  g_session->kv.v_metadata_offset == kv->v_metadata_offset &&
                  g_session->kv.sequence_metadata_offset == kv->sequence_metadata_offset &&
                  g_session->layers.size() == layers,
              "row shapes must share the original KV allocation and layer count");
    auto session = std::make_unique<Session>();
    session->rows = rows;
    session->first_position = first_position;
    session->slot_count = slot_count;
    session->workspace = *workspace;
    session->kv = *kv;
    session->control.allocate(128);
    session->shards.reserve((layers + kLayersPerShard - 1) / kLayersPerShard);
    session->layers.reserve(layers);
    for (uint32_t i = 0; i < layers; ++i)
      load_layer(session.get(), context_directory, i, layers);
    // Publish the borrowed pointer only after map allocation succeeds. An OOM
    // during insertion must leave the previous row-shape session valid.
    const auto inserted = g_sessions.emplace(rows, std::move(session));
    g_session = inserted.first->second.get();
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    return reject(error_message, error_message_bytes, error.what(), TQ_STATUS_EXECUTION_ERROR);
  } catch (...) {
    return reject(error_message, error_message_bytes,
                  "unknown decoder-layer prepare failure", TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_layer_htp_execute(
    uint32_t rows, uint32_t layer, uint32_t position,
    uint32_t sequence_length, char* error_message,
    uint64_t error_message_bytes) {
  error_text(error_message, error_message_bytes, "");
  const auto selected = g_sessions.find(rows);
  if (selected != g_sessions.end() && (g_session == nullptr || g_session->next_layer == 0))
    g_session = selected->second.get();
  if (g_session != nullptr)
    for (auto& item : g_session->layers) item->output_valid = false;
  if (g_session == nullptr || rows != g_session->rows ||
      layer >= g_session->layers.size() ||
      layer != g_session->next_layer ||
      (layer != 0 && position != g_session->active_position) ||
      position < g_session->first_position ||
      (position - g_session->first_position) / rows >= g_session->slot_count ||
      position % rows != 0 ||
      position > g_session->kv.max_tokens ||
      rows > g_session->kv.max_tokens - position ||
      sequence_length != position + rows ||
      sequence_length > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
    return reject(error_message, error_message_bytes,
                  "invalid decoder-layer row/layer/position/sequence invocation");
  uint32_t committed = 0;
  std::memcpy(&committed,
               g_session->kv.sequence_metadata + layer * kLayerMetadataBytes,
               sizeof(committed));
  if (committed != position)
    return reject(error_message, error_message_bytes,
                  "decoder-layer position differs from committed sequence length");
  auto& graph = *g_session->layers[layer];
  *reinterpret_cast<int32_t*>(g_session->control.data) = static_cast<int32_t>(position);
  *reinterpret_cast<int32_t*>(g_session->control.data + 64) = static_cast<int32_t>(sequence_length);
  try {
    if (graph.rolling_slots) bind_rolling_slot(g_session, &graph, layer, position, true);
    auto& outputs = graph.rolling_slots ? graph.rolling_outputs
        : graph.slot_outputs[(position - g_session->first_position) / rows];
    ExecuteProfile profile;
    profile.create();
    const auto start = Clock::now();
    const auto status = g_config.qnn.graphExecute(
        graph.graph, graph.inputs.data(), static_cast<uint32_t>(graph.inputs.size()),
        outputs.data(), static_cast<uint32_t>(outputs.size()), profile.handle, nullptr);
    const uint64_t graph_ns = elapsed(start);
    g_counters.graph_execute_ns += graph_ns;
    ++g_counters.graph_executes;
    if (profile.handle != nullptr) {
      require(std::fprintf(stderr,
                           "DECODER_LAYER_PROFILE_EXECUTE layer=%u position=%u rows=%u "
                           "sequence_length=%u level=%u graph_ns=%llu status=%llu\n",
                           layer, position, rows, sequence_length, g_config.profile_level,
                           static_cast<unsigned long long>(graph_ns),
                           static_cast<unsigned long long>(status)) >= 0,
              "decoder-layer profile wall-time log write failed");
    }
    if (status != QNN_SUCCESS)
      return reject(error_message, error_message_bytes,
                    "decoder-layer graphExecute failed layer=" + std::to_string(layer) +
                        " rc=" + std::to_string(static_cast<unsigned long long>(status)),
                    TQ_STATUS_EXECUTION_ERROR);
    // Event extraction and profile allocation/free are not graph execution time.
    // A diagnostic failure remains fail-closed: no valid output or next-layer
    // advance, and the caller must not commit KV metadata after this failure.
    collect_profile(profile, layer, position, rows);
    profile.close();
    graph.output_valid = true;
    g_session->active_position = position;
    g_session->next_layer =
        layer + 1 == g_session->layers.size() ? 0 : layer + 1;
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    return reject(error_message, error_message_bytes, error.what(), TQ_STATUS_EXECUTION_ERROR);
  } catch (...) {
    return reject(error_message, error_message_bytes,
                  "unknown decoder-layer profiling or execution failure", TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_layer_htp_output(
    uint32_t layer, const char* name, TqDecoderResidentTensor* tensor,
    char* error_message, uint64_t error_message_bytes) {
  error_text(error_message, error_message_bytes, "");
  if (g_session == nullptr || layer >= g_session->layers.size() || name == nullptr ||
      tensor == nullptr || !g_session->layers[layer]->output_valid)
    return reject(error_message, error_message_bytes,
                  "decoder-layer output requires the most recent successful layer execute");
  const auto& views = g_session->layers[layer]->views;
  const auto found = views.find(name);
  if (found == views.end())
    return reject(error_message, error_message_bytes,
                  "decoder-layer graph does not expose requested output");
  *tensor = found->second;
  return TQ_STATUS_OK;
}

extern "C" void tq_decoder_layer_htp_counters(TqDecoderLayerCounters* counters) {
  if (counters != nullptr) *counters = g_counters;
}
extern "C" void tq_decoder_layer_htp_reset_counters(void) {
  const auto live = g_counters.slot_live_handles;
  g_counters = TqDecoderLayerCounters{};
  g_counters.slot_live_handles = live;
  g_counters.slot_peak_handles = live;
}
extern "C" void tq_decoder_layer_htp_shutdown(void) { clear(); }
