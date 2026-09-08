// Phase-5 HTP-resident decoder glue adapter.
//
// One rpcmem allocation per fixed row shape holds hidden state and every
// projection/non-linearity intermediate.  The main QNN linear runtime and this
// adapter register regions of that same allocation in their own contexts.
// Decoder invocations only select persistent memhandles and graphExecute; no
// invocation-time registration, allocation, CPU elementwise fallback, or
// intermediate memcpy is permitted.
#include "tq_decoder_resident_api.h"

#include "HTP/QnnHtpMem.h"
#include "QnnContext.h"
#include "QnnGraph.h"
#include "QnnInterface.h"
#include "QnnMem.h"
#include "QnnTensor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

extern "C" uint32_t tq_kv_append_htp_release_runtime(
    void* backend_handle, char* error_message, uint64_t error_message_bytes);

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

constexpr int kRpcHeapSystem = 25;
constexpr uint32_t kRpcFlags = 1;
constexpr uint64_t kAlignment = 64;
constexpr uint32_t kExpectedGraphs = 8;
constexpr const char* kGraphNames[kExpectedGraphs] = {
    "tq_decoder_rmsnorm",       "tq_decoder_q_rope",
    "tq_decoder_k_rope",        "tq_decoder_v_cast",
    "tq_decoder_context_cast",  "tq_decoder_residual_rmsnorm",
    "tq_decoder_silu_multiply", "tq_decoder_residual"};

void* g_rpc_library = nullptr;
RpcAllocFn g_rpc_alloc = nullptr;
RpcFreeFn g_rpc_free = nullptr;
RpcToFdFn g_rpc_to_fd = nullptr;

bool ensure_rpc() {
  if (g_rpc_library == nullptr) {
    g_rpc_library = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (g_rpc_library == nullptr) return false;
    g_rpc_alloc = reinterpret_cast<RpcAllocFn>(
        dlsym(g_rpc_library, "rpcmem_alloc"));
    g_rpc_free = reinterpret_cast<RpcFreeFn>(
        dlsym(g_rpc_library, "rpcmem_free"));
    g_rpc_to_fd = reinterpret_cast<RpcToFdFn>(
        dlsym(g_rpc_library, "rpcmem_to_fd"));
  }
  return g_rpc_alloc != nullptr && g_rpc_free != nullptr &&
         g_rpc_to_fd != nullptr;
}

void write_error(char* destination, uint64_t capacity,
                 const std::string& message) {
  if (destination == nullptr || capacity == 0) return;
  const uint64_t copied = std::min<uint64_t>(capacity - 1, message.size());
  std::memcpy(destination, message.data(), static_cast<size_t>(copied));
  destination[copied] = '\0';
}

bool checked_add(uint64_t left, uint64_t right, uint64_t* result) {
  if (result == nullptr || right > std::numeric_limits<uint64_t>::max() - left)
    return false;
  *result = left + right;
  return true;
}

bool checked_mul(uint64_t left, uint64_t right, uint64_t* result) {
  if (result == nullptr ||
      (left != 0 && right > std::numeric_limits<uint64_t>::max() / left))
    return false;
  *result = left * right;
  return true;
}

bool align_up(uint64_t value, uint64_t* result) {
  if (value > std::numeric_limits<uint64_t>::max() - (kAlignment - 1))
    return false;
  *result = (value + kAlignment - 1) & ~(kAlignment - 1);
  return true;
}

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

void set_tensor_handle(Qnn_Tensor_t* tensor, Qnn_MemHandle_t handle) {
  if (tensor->version == QNN_TENSOR_VERSION_1) {
    tensor->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor->v1.memHandle = handle;
  } else {
    tensor->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor->v2.memHandle = handle;
  }
}

class RpcBuffer {
 public:
  RpcBuffer() = default;
  RpcBuffer(const RpcBuffer&) = delete;
  RpcBuffer& operator=(const RpcBuffer&) = delete;
  ~RpcBuffer() { reset(); }

  bool allocate(uint64_t bytes) {
    reset();
    if (bytes == 0 || bytes > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        !ensure_rpc()) {
      return false;
    }
    data_ = static_cast<uint8_t*>(
        g_rpc_alloc(kRpcHeapSystem, kRpcFlags, static_cast<int>(bytes)));
    if (data_ == nullptr) return false;
    bytes_ = bytes;
    std::memset(data_, 0, static_cast<size_t>(bytes_));
    return fd() >= 0;
  }

  void reset() noexcept {
    if (data_ != nullptr && g_rpc_free != nullptr) g_rpc_free(data_);
    data_ = nullptr;
    bytes_ = 0;
  }

  uint8_t* data() const { return data_; }
  uint64_t bytes() const { return bytes_; }
  int fd() const {
    return data_ != nullptr && g_rpc_to_fd != nullptr ? g_rpc_to_fd(data_) : -1;
  }

 private:
  uint8_t* data_ = nullptr;
  uint64_t bytes_ = 0;
};

class MemHandle {
 public:
  MemHandle() = default;
  MemHandle(const MemHandle&) = delete;
  MemHandle& operator=(const MemHandle&) = delete;
  MemHandle(MemHandle&& other) noexcept { move_from(std::move(other)); }
  MemHandle& operator=(MemHandle&& other) noexcept {
    if (this != &other) {
      reset();
      move_from(std::move(other));
    }
    return *this;
  }
  ~MemHandle() { reset(); }

  void adopt(const QNN_INTERFACE_VER_TYPE* qnn, Qnn_MemHandle_t handle) {
    reset();
    qnn_ = qnn;
    handle_ = handle;
  }
  void reset() noexcept {
    if (qnn_ != nullptr && handle_ != nullptr && qnn_->memDeRegister != nullptr) {
      Qnn_MemHandle_t handle = handle_;
      (void)qnn_->memDeRegister(&handle, 1);
    }
    qnn_ = nullptr;
    handle_ = nullptr;
  }
  Qnn_MemHandle_t get() const { return handle_; }

 private:
  void move_from(MemHandle&& other) {
    qnn_ = other.qnn_;
    handle_ = other.handle_;
    other.qnn_ = nullptr;
    other.handle_ = nullptr;
  }
  const QNN_INTERFACE_VER_TYPE* qnn_ = nullptr;
  Qnn_MemHandle_t handle_ = nullptr;
};

struct Config {
  QNN_INTERFACE_VER_TYPE qnn{};
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  void* lease_backend = nullptr;
  std::string model_r1;
  std::string model_prefill;
  bool configured = false;
};

struct Geometry {
  uint32_t layers = 0;
  uint32_t hidden = 0;
  uint32_t intermediate = 0;
  uint32_t query_heads = 0;
  uint32_t kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t vocab = 0;
  float epsilon = 0.0f;
  float theta = 0.0f;
};

struct ConstantLayout {
  uint64_t input_norm = 0;
  uint64_t post_norm = 0;
  uint64_t q_norm = 0;
  uint64_t k_norm = 0;
  uint64_t final_norm = 0;
  uint64_t inverse_frequency = 0;
  uint64_t epsilon = 0;
  uint64_t position = 0;
  uint64_t total = 0;
};

struct Counters {
  TqDecoderResidentCounters value{};
  uint64_t graph_execute_ns = 0;
};

Config g_config;
Geometry g_geometry;
ConstantLayout g_constant_layout;
RpcBuffer g_constants;
Counters g_counters;

struct Graph {
  GraphInfo* info = nullptr;
};

struct Workspace {
  RpcBuffer allocation;
  TqDecoderWorkspaceDescriptor descriptor{};
  std::map<std::string, MemHandle> workspace_handles;
  std::vector<MemHandle> input_norm_handles;
  std::vector<MemHandle> post_norm_handles;
  std::vector<MemHandle> q_norm_handles;
  std::vector<MemHandle> k_norm_handles;
  MemHandle final_norm_handle;
  MemHandle inverse_frequency_handle;
  MemHandle epsilon_handle;
  MemHandle position_handle;
};

struct RowSession {
  uint32_t rows = 0;
  void* model_library = nullptr;
  Qnn_ContextHandle_t context = nullptr;
  GraphInfoPtr* graph_list = nullptr;
  uint32_t graph_count = 0;
  FreeGraphsFn free_graphs = nullptr;
  std::map<std::string, Graph> graphs;
  Workspace workspace;

  RowSession() = default;
  RowSession(const RowSession&) = delete;
  RowSession& operator=(const RowSession&) = delete;
  ~RowSession() { clear(); }

  void clear() noexcept {
    workspace.k_norm_handles.clear();
    workspace.q_norm_handles.clear();
    workspace.post_norm_handles.clear();
    workspace.input_norm_handles.clear();
    workspace.final_norm_handle.reset();
    workspace.inverse_frequency_handle.reset();
    workspace.epsilon_handle.reset();
    workspace.position_handle.reset();
    workspace.workspace_handles.clear();
    workspace.allocation.reset();
    if (graph_list != nullptr && free_graphs != nullptr) {
      (void)free_graphs(&graph_list, graph_count);
    }
    graph_list = nullptr;
    graph_count = 0;
    graphs.clear();
    if (context != nullptr && g_config.qnn.contextFree != nullptr) {
      (void)g_config.qnn.contextFree(context, nullptr);
    }
    context = nullptr;
    if (model_library != nullptr) dlclose(model_library);
    model_library = nullptr;
    free_graphs = nullptr;
  }
};

std::map<uint32_t, std::unique_ptr<RowSession>> g_rows;

bool add_region(TqDecoderResidentTensor* tensor, uint64_t elements_count,
                uint32_t data_type, uint32_t d0, uint32_t d1, uint32_t d2,
                uint32_t d3, uint64_t* cursor) {
  const uint64_t element_bytes =
      data_type == TQ_DECODER_TENSOR_FLOAT32 ? sizeof(float) : sizeof(uint16_t);
  uint64_t bytes = 0;
  uint64_t aligned = 0;
  uint64_t next = 0;
  if (!checked_mul(elements_count, element_bytes, &bytes) ||
      !align_up(*cursor, &aligned) || !checked_add(aligned, bytes, &next)) {
    return false;
  }
  tensor->offset = aligned;
  tensor->bytes = bytes;
  tensor->element_count = elements_count;
  tensor->data_type = data_type;
  tensor->rank = 4;
  tensor->dimensions[0] = d0;
  tensor->dimensions[1] = d1;
  tensor->dimensions[2] = d2;
  tensor->dimensions[3] = d3;
  *cursor = next;
  return true;
}

bool make_workspace_layout(uint32_t rows,
                           TqDecoderWorkspaceDescriptor* descriptor) {
  if (descriptor == nullptr) return false;
  TqDecoderWorkspaceDescriptor result{};
  result.struct_version = TQ_DECODER_RESIDENT_API_VERSION;
  result.struct_bytes = sizeof(result);
  result.rows = rows;
  result.hidden_size = g_geometry.hidden;
  result.intermediate_size = g_geometry.intermediate;
  result.query_heads = g_geometry.query_heads;
  result.kv_heads = g_geometry.kv_heads;
  result.head_dim = g_geometry.head_dim;
  result.vocab_size = g_geometry.vocab;
  uint64_t hidden = 0;
  uint64_t query = 0;
  uint64_t kv = 0;
  uint64_t intermediate = 0;
  uint64_t logits = 0;
  if (!checked_mul(rows, g_geometry.hidden, &hidden) ||
      !checked_mul(rows, g_geometry.query_heads, &query) ||
      !checked_mul(query, g_geometry.head_dim, &query) ||
      !checked_mul(rows, g_geometry.kv_heads, &kv) ||
      !checked_mul(kv, g_geometry.head_dim, &kv) ||
      !checked_mul(rows, g_geometry.intermediate, &intermediate) ||
      !checked_mul(rows, g_geometry.vocab, &logits)) {
    return false;
  }
  uint64_t cursor = 0;
  auto add = [&](TqDecoderResidentTensor* tensor, uint64_t count,
                 uint32_t type, uint32_t d1, uint32_t d2, uint32_t d3) {
    return add_region(tensor, count, type, 1, d1, d2, d3, &cursor);
  };
  if (!add(&result.hidden_a, hidden, TQ_DECODER_TENSOR_FLOAT32, 1, rows,
           g_geometry.hidden) ||
      !add(&result.hidden_b, hidden, TQ_DECODER_TENSOR_FLOAT32, 1, rows,
           g_geometry.hidden) ||
      !add(&result.attention_norm, hidden, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.hidden) ||
      !add(&result.q_projection, query, TQ_DECODER_TENSOR_FLOAT16, rows,
           g_geometry.query_heads, g_geometry.head_dim) ||
      !add(&result.k_projection, kv, TQ_DECODER_TENSOR_FLOAT16, rows,
           g_geometry.kv_heads, g_geometry.head_dim) ||
      !add(&result.v_projection, kv, TQ_DECODER_TENSOR_FLOAT16, rows,
           g_geometry.kv_heads, g_geometry.head_dim) ||
      !add(&result.query, query, TQ_DECODER_TENSOR_FLOAT32, rows,
           g_geometry.query_heads, g_geometry.head_dim) ||
      !add(&result.key, kv, TQ_DECODER_TENSOR_FLOAT32, rows,
           g_geometry.kv_heads, g_geometry.head_dim) ||
      !add(&result.value, kv, TQ_DECODER_TENSOR_FLOAT32, rows,
           g_geometry.kv_heads, g_geometry.head_dim) ||
      !add(&result.attention_context, query, TQ_DECODER_TENSOR_FLOAT32, rows,
           g_geometry.query_heads, g_geometry.head_dim) ||
      !add(&result.attention_context_fp16, query, TQ_DECODER_TENSOR_FLOAT16,
           rows, g_geometry.query_heads, g_geometry.head_dim) ||
      !add(&result.attention_branch, hidden, TQ_DECODER_TENSOR_FLOAT16, 1,
           rows, g_geometry.hidden) ||
      !add(&result.mlp_norm, hidden, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.hidden) ||
      !add(&result.gate, intermediate, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.intermediate) ||
      !add(&result.up, intermediate, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.intermediate) ||
      !add(&result.gated, intermediate, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.intermediate) ||
      !add(&result.down, hidden, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.hidden) ||
      !add(&result.final_norm, hidden, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.hidden) ||
      !add(&result.logits, logits, TQ_DECODER_TENSOR_FLOAT16, 1, rows,
           g_geometry.vocab) ||
      !align_up(cursor, &result.allocation_bytes)) {
    return false;
  }
  *descriptor = result;
  return true;
}

void bind_workspace_pointers(TqDecoderWorkspaceDescriptor* descriptor,
                             uint8_t* base) {
  descriptor->allocation_base = base;
  auto bind = [&](TqDecoderResidentTensor* tensor) {
    tensor->data = base + tensor->offset;
  };
  bind(&descriptor->hidden_a);
  bind(&descriptor->hidden_b);
  bind(&descriptor->attention_norm);
  bind(&descriptor->q_projection);
  bind(&descriptor->k_projection);
  bind(&descriptor->v_projection);
  bind(&descriptor->query);
  bind(&descriptor->key);
  bind(&descriptor->value);
  bind(&descriptor->attention_context);
  bind(&descriptor->attention_context_fp16);
  bind(&descriptor->attention_branch);
  bind(&descriptor->mlp_norm);
  bind(&descriptor->gate);
  bind(&descriptor->up);
  bind(&descriptor->gated);
  bind(&descriptor->down);
  bind(&descriptor->final_norm);
  bind(&descriptor->logits);
}

bool register_region(RowSession* row, int fd, uint64_t total, uint64_t offset,
                     const Qnn_Tensor_t& tensor, MemHandle* output,
                     std::string* error) {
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
  const Qnn_ErrorHandle_t status =
      g_config.qnn.memRegister(row->context, &descriptor, 1, &handle);
  if (status != QNN_SUCCESS || handle == nullptr) {
    *error = "QnnMem_register(decoder resident) failed rc=" +
             std::to_string(static_cast<unsigned long long>(status));
    return false;
  }
  output->adopt(&g_config.qnn, handle);
  ++g_counters.value.persistent_mem_registrations;
  return true;
}

GraphInfo* graph(RowSession* row, const char* name) {
  const auto found = row->graphs.find(name);
  return found == row->graphs.end() ? nullptr : found->second.info;
}

bool validate_graph(RowSession* row, const char* name, uint32_t inputs,
                    uint32_t outputs, std::string* error) {
  GraphInfo* info = graph(row, name);
  if (info == nullptr || info->graph == nullptr ||
      info->numInputTensors != inputs || info->numOutputTensors != outputs) {
    *error = std::string("decoder graph signature mismatch: ") + name;
    return false;
  }
  return true;
}

bool compose_row(RowSession* row, const std::string& path,
                 std::string* error) {
  const Qnn_ErrorHandle_t context_status = g_config.qnn.contextCreate(
      g_config.backend, g_config.device, nullptr, &row->context);
  if (context_status != QNN_SUCCESS) {
    *error = "QnnContext_create(decoder) failed rc=" +
             std::to_string(static_cast<unsigned long long>(context_status));
    return false;
  }
  row->model_library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (row->model_library == nullptr) {
    *error = "dlopen(decoder model) failed";
    return false;
  }
  auto compose = reinterpret_cast<ComposeFn>(
      dlsym(row->model_library, "QnnModel_composeGraphs"));
  row->free_graphs = reinterpret_cast<FreeGraphsFn>(
      dlsym(row->model_library, "QnnModel_freeGraphsInfo"));
  if (compose == nullptr || row->free_graphs == nullptr) {
    *error = "decoder model compose/free symbols are missing";
    return false;
  }
  if (compose(g_config.backend, g_config.qnn, row->context, nullptr, 0,
              &row->graph_list, &row->graph_count, false, nullptr,
              QNN_LOG_LEVEL_ERROR) != 0 ||
      row->graph_count != kExpectedGraphs || row->graph_list == nullptr) {
    *error = "QnnModel_composeGraphs(decoder) failed";
    return false;
  }
  for (uint32_t index = 0; index < row->graph_count; ++index) {
    GraphInfo* info = row->graph_list[index];
    if (info == nullptr || info->graphName == nullptr ||
        !row->graphs.emplace(info->graphName, Graph{info}).second) {
      *error = "decoder model graph inventory is invalid";
      return false;
    }
  }
  const uint32_t expected_inputs[kExpectedGraphs] = {3, 5, 5, 1, 1, 4, 2, 2};
  const uint32_t expected_outputs[kExpectedGraphs] = {1, 1, 1, 1, 1, 2, 1, 1};
  for (uint32_t index = 0; index < kExpectedGraphs; ++index) {
    if (!validate_graph(row, kGraphNames[index], expected_inputs[index],
                        expected_outputs[index], error)) {
      return false;
    }
    const Qnn_ErrorHandle_t status = g_config.qnn.graphFinalize(
        graph(row, kGraphNames[index])->graph, nullptr, nullptr);
    if (status != QNN_SUCCESS) {
      *error = std::string("QnnGraph_finalize(decoder) failed for ") +
               kGraphNames[index] + " rc=" +
               std::to_string(static_cast<unsigned long long>(status));
      return false;
    }
  }
  return true;
}

bool build_constant_layout(std::string* error) {
  uint64_t cursor = 0;
  auto region = [&](uint64_t count, uint64_t element_bytes,
                    uint64_t* offset) {
    uint64_t aligned = 0;
    uint64_t bytes = 0;
    uint64_t next = 0;
    if (!align_up(cursor, &aligned) || !checked_mul(count, element_bytes, &bytes) ||
        !checked_add(aligned, bytes, &next)) {
      return false;
    }
    *offset = aligned;
    cursor = next;
    return true;
  };
  if (!region(static_cast<uint64_t>(g_geometry.layers) * g_geometry.hidden,
              sizeof(float), &g_constant_layout.input_norm) ||
      !region(static_cast<uint64_t>(g_geometry.layers) * g_geometry.hidden,
              sizeof(float), &g_constant_layout.post_norm) ||
      !region(static_cast<uint64_t>(g_geometry.layers) * g_geometry.head_dim,
              sizeof(float), &g_constant_layout.q_norm) ||
      !region(static_cast<uint64_t>(g_geometry.layers) * g_geometry.head_dim,
              sizeof(float), &g_constant_layout.k_norm) ||
      !region(g_geometry.hidden, sizeof(float),
              &g_constant_layout.final_norm) ||
      !region(g_geometry.head_dim / 2, sizeof(float),
              &g_constant_layout.inverse_frequency) ||
      !region(1, sizeof(float), &g_constant_layout.epsilon) ||
      !region(1, sizeof(int32_t), &g_constant_layout.position) ||
      !align_up(cursor, &g_constant_layout.total) ||
      !g_constants.allocate(g_constant_layout.total)) {
    *error = "rpcmem allocation/layout for decoder constants failed";
    return false;
  }
  return true;
}

void copy_f32(uint64_t offset, const float* source, uint64_t count) {
  std::memcpy(g_constants.data() + offset, source,
              static_cast<size_t>(count * sizeof(float)));
}

bool copy_constants(const TqDecoderLayerWeights* layers,
                    TqConstTensorF32 final_norm, std::string* error) {
  if (layers == nullptr || final_norm.data == nullptr ||
      final_norm.element_count != g_geometry.hidden) {
    *error = "decoder norm weights are missing or malformed";
    return false;
  }
  for (uint32_t layer = 0; layer < g_geometry.layers; ++layer) {
    const TqDecoderLayerWeights& weights = layers[layer];
    if (weights.input_norm.data == nullptr ||
        weights.input_norm.element_count != g_geometry.hidden ||
        weights.post_attention_norm.data == nullptr ||
        weights.post_attention_norm.element_count != g_geometry.hidden ||
        weights.query_head_norm.data == nullptr ||
        weights.query_head_norm.element_count != g_geometry.head_dim ||
        weights.key_head_norm.data == nullptr ||
        weights.key_head_norm.element_count != g_geometry.head_dim) {
      *error = "decoder layer norm weight geometry mismatch";
      return false;
    }
    for (const TqConstTensorF32* tensor :
         {&weights.input_norm, &weights.post_attention_norm,
          &weights.query_head_norm, &weights.key_head_norm}) {
      for (uint64_t index = 0; index < tensor->element_count; ++index) {
        if (!std::isfinite(tensor->data[index])) {
          *error = "decoder norm weight contains a non-finite value";
          return false;
        }
      }
    }
    copy_f32(g_constant_layout.input_norm +
                 static_cast<uint64_t>(layer) * g_geometry.hidden * sizeof(float),
             weights.input_norm.data, g_geometry.hidden);
    copy_f32(g_constant_layout.post_norm +
                 static_cast<uint64_t>(layer) * g_geometry.hidden * sizeof(float),
             weights.post_attention_norm.data, g_geometry.hidden);
    copy_f32(g_constant_layout.q_norm +
                 static_cast<uint64_t>(layer) * g_geometry.head_dim * sizeof(float),
             weights.query_head_norm.data, g_geometry.head_dim);
    copy_f32(g_constant_layout.k_norm +
                 static_cast<uint64_t>(layer) * g_geometry.head_dim * sizeof(float),
             weights.key_head_norm.data, g_geometry.head_dim);
  }
  copy_f32(g_constant_layout.final_norm, final_norm.data, g_geometry.hidden);
  float* frequencies = reinterpret_cast<float*>(
      g_constants.data() + g_constant_layout.inverse_frequency);
  for (uint32_t channel = 0; channel < g_geometry.head_dim / 2; ++channel) {
    frequencies[channel] = powf(
        g_geometry.theta,
        -2.0f * static_cast<float>(channel) /
            static_cast<float>(g_geometry.head_dim));
  }
  *reinterpret_cast<float*>(g_constants.data() + g_constant_layout.epsilon) =
      g_geometry.epsilon;
  *reinterpret_cast<int32_t*>(g_constants.data() + g_constant_layout.position) = 0;
  return true;
}

bool register_workspace(RowSession* row, std::string* error) {
  Workspace& workspace = row->workspace;
  if (!make_workspace_layout(row->rows, &workspace.descriptor) ||
      !workspace.allocation.allocate(workspace.descriptor.allocation_bytes)) {
    *error = "rpcmem allocation for decoder workspace failed";
    return false;
  }
  bind_workspace_pointers(&workspace.descriptor, workspace.allocation.data());
  workspace.descriptor.allocation_identity =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workspace.allocation.data()));
  const int workspace_fd = workspace.allocation.fd();
  const int constants_fd = g_constants.fd();
  if (workspace_fd < 0 || constants_fd < 0) {
    *error = "rpcmem_to_fd(decoder workspace/constants) failed";
    return false;
  }
  auto reg_workspace = [&](const char* key, const TqDecoderResidentTensor& region,
                           const Qnn_Tensor_t& tensor) {
    MemHandle handle;
    if (!register_region(row, workspace_fd, workspace.allocation.bytes(),
                         region.offset, tensor, &handle, error)) {
      return false;
    }
    workspace.workspace_handles.emplace(key, std::move(handle));
    return true;
  };
  GraphInfo* rms = graph(row, kGraphNames[0]);
  GraphInfo* q = graph(row, kGraphNames[1]);
  GraphInfo* k = graph(row, kGraphNames[2]);
  GraphInfo* v = graph(row, kGraphNames[3]);
  GraphInfo* context = graph(row, kGraphNames[4]);
  GraphInfo* residual_rms = graph(row, kGraphNames[5]);
  GraphInfo* silu = graph(row, kGraphNames[6]);
  GraphInfo* residual = graph(row, kGraphNames[7]);
  const auto& d = workspace.descriptor;
  if (!reg_workspace("hidden_a", d.hidden_a, rms->inputTensors[0]) ||
      !reg_workspace("hidden_b", d.hidden_b, residual_rms->outputTensors[0]) ||
      !reg_workspace("attention_norm", d.attention_norm,
                     rms->outputTensors[0]) ||
      !reg_workspace("q_projection", d.q_projection, q->inputTensors[0]) ||
      !reg_workspace("k_projection", d.k_projection, k->inputTensors[0]) ||
      !reg_workspace("v_projection", d.v_projection, v->inputTensors[0]) ||
      !reg_workspace("query", d.query, q->outputTensors[0]) ||
      !reg_workspace("key", d.key, k->outputTensors[0]) ||
      !reg_workspace("value", d.value, v->outputTensors[0]) ||
      !reg_workspace("attention_context", d.attention_context,
                     context->inputTensors[0]) ||
      !reg_workspace("attention_context_fp16", d.attention_context_fp16,
                     context->outputTensors[0]) ||
      !reg_workspace("attention_branch", d.attention_branch,
                     residual_rms->inputTensors[1]) ||
      !reg_workspace("mlp_norm", d.mlp_norm, residual_rms->outputTensors[1]) ||
      !reg_workspace("gate", d.gate, silu->inputTensors[0]) ||
      !reg_workspace("up", d.up, silu->inputTensors[1]) ||
      !reg_workspace("gated", d.gated, silu->outputTensors[0]) ||
      !reg_workspace("down", d.down, residual->inputTensors[1]) ||
      !reg_workspace("final_norm", d.final_norm, rms->outputTensors[0])) {
    return false;
  }

  auto register_weight_vector = [&](uint64_t base, uint64_t stride,
                                    const Qnn_Tensor_t& tensor,
                                    std::vector<MemHandle>* handles) {
    handles->resize(g_geometry.layers);
    for (uint32_t layer = 0; layer < g_geometry.layers; ++layer) {
      if (!register_region(row, constants_fd, g_constants.bytes(),
                           base + static_cast<uint64_t>(layer) * stride,
                           tensor, &(*handles)[layer], error)) {
        return false;
      }
    }
    return true;
  };
  if (!register_weight_vector(g_constant_layout.input_norm,
                              static_cast<uint64_t>(g_geometry.hidden) * sizeof(float),
                              rms->inputTensors[1],
                              &workspace.input_norm_handles) ||
      !register_weight_vector(g_constant_layout.post_norm,
                              static_cast<uint64_t>(g_geometry.hidden) * sizeof(float),
                              residual_rms->inputTensors[2],
                              &workspace.post_norm_handles) ||
      !register_weight_vector(g_constant_layout.q_norm,
                              static_cast<uint64_t>(g_geometry.head_dim) * sizeof(float),
                              q->inputTensors[1], &workspace.q_norm_handles) ||
      !register_weight_vector(g_constant_layout.k_norm,
                              static_cast<uint64_t>(g_geometry.head_dim) * sizeof(float),
                              k->inputTensors[1], &workspace.k_norm_handles) ||
      !register_region(row, constants_fd, g_constants.bytes(),
                       g_constant_layout.final_norm, rms->inputTensors[1],
                       &workspace.final_norm_handle, error) ||
      !register_region(row, constants_fd, g_constants.bytes(),
                       g_constant_layout.inverse_frequency, q->inputTensors[2],
                       &workspace.inverse_frequency_handle, error) ||
      !register_region(row, constants_fd, g_constants.bytes(),
                       g_constant_layout.epsilon, rms->inputTensors[2],
                       &workspace.epsilon_handle, error) ||
      !register_region(row, constants_fd, g_constants.bytes(),
                       g_constant_layout.position, q->inputTensors[3],
                       &workspace.position_handle, error)) {
    return false;
  }
  ++g_counters.value.workspaces_created;
  return true;
}

Qnn_MemHandle_t handle(RowSession* row, const char* key) {
  const auto found = row->workspace.workspace_handles.find(key);
  return found == row->workspace.workspace_handles.end() ? nullptr
                                                          : found->second.get();
}

uint32_t execute(RowSession* row, const char* graph_name,
                 const std::vector<Qnn_MemHandle_t>& inputs,
                 const std::vector<Qnn_MemHandle_t>& outputs,
                 std::string* error) {
  GraphInfo* info = graph(row, graph_name);
  if (info == nullptr || info->numInputTensors != inputs.size() ||
      info->numOutputTensors != outputs.size()) {
    *error = std::string("decoder execute signature mismatch: ") + graph_name;
    return TQ_STATUS_INVALID_ARGUMENT;
  }
  std::vector<Qnn_Tensor_t> input_tensors(
      info->inputTensors, info->inputTensors + info->numInputTensors);
  std::vector<Qnn_Tensor_t> output_tensors(
      info->outputTensors, info->outputTensors + info->numOutputTensors);
  for (uint32_t index = 0; index < info->numInputTensors; ++index) {
    if (inputs[index] == nullptr) {
      *error = "decoder input memhandle is null";
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    set_tensor_handle(&input_tensors[index], inputs[index]);
  }
  for (uint32_t index = 0; index < info->numOutputTensors; ++index) {
    if (outputs[index] == nullptr) {
      *error = "decoder output memhandle is null";
      return TQ_STATUS_INVALID_ARGUMENT;
    }
    set_tensor_handle(&output_tensors[index], outputs[index]);
  }
  const auto execute_started = std::chrono::steady_clock::now();
  const Qnn_ErrorHandle_t status = g_config.qnn.graphExecute(
      info->graph, input_tensors.data(), info->numInputTensors,
      output_tensors.data(), info->numOutputTensors, nullptr, nullptr);
  const auto execute_elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - execute_started).count();
  if (execute_elapsed < 0 ||
      !checked_add(g_counters.graph_execute_ns,
                   static_cast<uint64_t>(execute_elapsed),
                   &g_counters.graph_execute_ns)) {
    *error = "decoder graphExecute timer overflow or clock regression";
    return TQ_STATUS_EXECUTION_ERROR;
  }
  if (status != QNN_SUCCESS) {
    *error = std::string("QnnGraph_execute(decoder) failed for ") + graph_name +
             " rc=" + std::to_string(static_cast<unsigned long long>(status));
    return TQ_STATUS_EXECUTION_ERROR;
  }
  ++g_counters.value.graph_executes;
  return TQ_STATUS_OK;
}

RowSession* row_session(uint32_t rows, std::string* error) {
  const auto found = g_rows.find(rows);
  if (found == g_rows.end() || found->second == nullptr) {
    *error = "decoder row shape was not prepared";
    return nullptr;
  }
  return found->second.get();
}

uint32_t reject(char* error_message, uint64_t error_message_bytes,
                const std::string& error,
                uint32_t status = TQ_STATUS_INVALID_ARGUMENT) {
  ++g_counters.value.rejected_calls;
  write_error(error_message, error_message_bytes, error);
  return status;
}

void reset_state(bool release_lease) noexcept {
  g_rows.clear();
  g_constants.reset();
  g_constant_layout = ConstantLayout{};
  g_geometry = Geometry{};
  const void* lease = g_config.lease_backend;
  g_config = Config{};
  if (release_lease && lease != nullptr) {
    char error[128]{};
    (void)tq_kv_append_htp_release_runtime(
        const_cast<void*>(lease), error, sizeof(error));
  }
}

}  // namespace

static_assert(sizeof(TqDecoderWorkspaceDescriptor) ==
                  TQ_DECODER_WORKSPACE_DESCRIPTOR_V1_BYTES,
              "frozen decoder workspace descriptor size changed");

extern "C" uint32_t tq_decoder_resident_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    void* append_runtime_lease, const char* model_r1,
    const char* model_prefill, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (g_config.configured || !g_rows.empty() || qnn_provider == nullptr ||
        backend_handle == nullptr || append_runtime_lease != backend_handle ||
        model_r1 == nullptr || model_prefill == nullptr || model_r1[0] == '\0' ||
        model_prefill[0] == '\0') {
      return reject(error_message, error_message_bytes,
                    "decoder shared configuration is malformed or already active");
    }
    const auto* provider = static_cast<const QnnInterface_t*>(qnn_provider);
    g_config.qnn = provider->QNN_INTERFACE_VER_NAME;
    if (g_config.qnn.contextCreate == nullptr ||
        g_config.qnn.contextFree == nullptr ||
        g_config.qnn.graphFinalize == nullptr ||
        g_config.qnn.graphExecute == nullptr ||
        g_config.qnn.memRegister == nullptr ||
        g_config.qnn.memDeRegister == nullptr) {
      return reject(error_message, error_message_bytes,
                    "shared QNN runtime lacks decoder APIs");
    }
    g_config.backend = static_cast<Qnn_BackendHandle_t>(backend_handle);
    g_config.device = static_cast<Qnn_DeviceHandle_t>(device_handle);
    g_config.lease_backend = append_runtime_lease;
    g_config.model_r1 = model_r1;
    g_config.model_prefill = model_prefill;
    g_config.configured = true;
    ++g_counters.value.sessions_created;
    return TQ_STATUS_OK;
  } catch (...) {
    reset_state(false);
    return reject(error_message, error_message_bytes,
                  "unknown decoder shared configuration failure",
                  TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_resident_htp_prepare(
    uint32_t layers, uint32_t hidden_size, uint32_t intermediate_size,
    uint32_t query_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t vocab_size, float rms_epsilon, float rope_theta,
    const TqDecoderLayerWeights* layer_weights,
    TqConstTensorF32 final_norm, const uint32_t* row_shapes,
    uint32_t row_shape_count, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (!g_config.configured || !g_rows.empty() || layers == 0 ||
        hidden_size == 0 || intermediate_size == 0 || query_heads == 0 ||
        kv_heads == 0 || head_dim == 0 || head_dim > 256 ||
        (head_dim & 1u) != 0 || query_heads % kv_heads != 0 ||
        vocab_size == 0 ||
        !std::isfinite(rms_epsilon) || rms_epsilon <= 0.0f ||
        !std::isfinite(rope_theta) || rope_theta <= 0.0f ||
        row_shapes == nullptr || row_shape_count == 0) {
      return reject(error_message, error_message_bytes,
                    "decoder prepare geometry is invalid");
    }
    g_geometry = Geometry{layers, hidden_size, intermediate_size, query_heads,
                          kv_heads, head_dim, vocab_size, rms_epsilon,
                          rope_theta};
    std::string error;
    if (!build_constant_layout(&error) ||
        !copy_constants(layer_weights, final_norm, &error)) {
      reset_state(true);
      return reject(error_message, error_message_bytes, error,
                    TQ_STATUS_EXECUTION_ERROR);
    }
    for (uint32_t index = 0; index < row_shape_count; ++index) {
      const uint32_t rows = row_shapes[index];
      if (rows == 0 || g_rows.count(rows) != 0) {
        reset_state(true);
        return reject(error_message, error_message_bytes,
                      "decoder row shapes must be positive and unique");
      }
      auto created = std::unique_ptr<RowSession>(new RowSession());
      created->rows = rows;
      const std::string& path = rows == 1 ? g_config.model_r1
                                          : g_config.model_prefill;
      if (!compose_row(created.get(), path, &error) ||
          !register_workspace(created.get(), &error)) {
        reset_state(true);
        return reject(error_message, error_message_bytes, error,
                      TQ_STATUS_EXECUTION_ERROR);
      }
      g_rows.emplace(rows, std::move(created));
    }
    return TQ_STATUS_OK;
  } catch (...) {
    reset_state(true);
    return reject(error_message, error_message_bytes,
                  "unknown decoder prepare failure",
                  TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_resident_htp_workspace(
    uint32_t rows, TqDecoderWorkspaceDescriptor* workspace,
    char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    if (workspace == nullptr ||
        workspace->struct_version != TQ_DECODER_RESIDENT_API_VERSION ||
        workspace->struct_bytes < sizeof(TqDecoderWorkspaceDescriptor)) {
      return reject(error_message, error_message_bytes,
                    "decoder workspace caller descriptor is invalid");
    }
    std::string error;
    RowSession* row = row_session(rows, &error);
    if (row == nullptr) return reject(error_message, error_message_bytes, error);
    const uint32_t capacity = workspace->struct_bytes;
    const TqDecoderWorkspaceDescriptor result = row->workspace.descriptor;
    std::memcpy(workspace, &result,
                std::min<size_t>(capacity, sizeof(result)));
    return TQ_STATUS_OK;
  } catch (...) {
    return reject(error_message, error_message_bytes,
                  "unknown decoder workspace query failure",
                  TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_resident_htp_load_hidden(
    uint32_t rows, const float* hidden, uint64_t element_count,
    char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  try {
    std::string error;
    RowSession* row = row_session(rows, &error);
    if (row == nullptr || hidden == nullptr ||
        element_count != row->workspace.descriptor.hidden_a.element_count) {
      return reject(error_message, error_message_bytes,
                    row == nullptr ? error : "decoder hidden seed geometry mismatch");
    }
    for (uint64_t index = 0; index < element_count; ++index) {
      if (!std::isfinite(hidden[index])) {
        return reject(error_message, error_message_bytes,
                      "decoder hidden seed contains a non-finite value");
      }
    }
    std::memcpy(row->workspace.descriptor.hidden_a.data, hidden,
                static_cast<size_t>(element_count * sizeof(float)));
    ++g_counters.value.host_hidden_loads;
    g_counters.value.host_hidden_load_bytes += element_count * sizeof(float);
    return TQ_STATUS_OK;
  } catch (...) {
    return reject(error_message, error_message_bytes,
                  "unknown decoder hidden load failure",
                  TQ_STATUS_EXECUTION_ERROR);
  }
}

extern "C" uint32_t tq_decoder_resident_htp_attention_norm(
    uint32_t rows, uint32_t layer, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr || layer >= g_geometry.layers)
    return reject(error_message, error_message_bytes,
                  row == nullptr ? error : "decoder layer is out of range");
  const uint32_t status = execute(
      row, kGraphNames[0],
      {handle(row, "hidden_a"), row->workspace.input_norm_handles[layer].get(),
       row->workspace.epsilon_handle.get()},
      {handle(row, "attention_norm")}, &error);
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" uint32_t tq_decoder_resident_htp_qkv_postprocess(
    uint32_t rows, uint32_t layer, uint32_t position, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr || layer >= g_geometry.layers ||
      position > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
    return reject(error_message, error_message_bytes,
                  row == nullptr ? error : "decoder QKV invocation is invalid");
  *reinterpret_cast<int32_t*>(g_constants.data() + g_constant_layout.position) =
      static_cast<int32_t>(position);
  const std::vector<Qnn_MemHandle_t> common = {
      row->workspace.inverse_frequency_handle.get(),
      row->workspace.position_handle.get(),
      row->workspace.epsilon_handle.get()};
  uint32_t status = execute(
      row, kGraphNames[1],
      {handle(row, "q_projection"), row->workspace.q_norm_handles[layer].get(),
       common[0], common[1], common[2]},
      {handle(row, "query")}, &error);
  if (status == TQ_STATUS_OK) {
    status = execute(
        row, kGraphNames[2],
        {handle(row, "k_projection"), row->workspace.k_norm_handles[layer].get(),
         common[0], common[1], common[2]},
        {handle(row, "key")}, &error);
  }
  if (status == TQ_STATUS_OK) {
    status = execute(row, kGraphNames[3], {handle(row, "v_projection")},
                     {handle(row, "value")}, &error);
  }
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" uint32_t tq_decoder_resident_htp_context_to_fp16(
    uint32_t rows, char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr) return reject(error_message, error_message_bytes, error);
  const uint32_t status = execute(
      row, kGraphNames[4], {handle(row, "attention_context")},
      {handle(row, "attention_context_fp16")}, &error);
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" uint32_t tq_decoder_resident_htp_attention_residual_norm(
    uint32_t rows, uint32_t layer, char* error_message,
    uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr || layer >= g_geometry.layers)
    return reject(error_message, error_message_bytes,
                  row == nullptr ? error : "decoder layer is out of range");
  const uint32_t status = execute(
      row, kGraphNames[5],
      {handle(row, "hidden_a"), handle(row, "attention_branch"),
       row->workspace.post_norm_handles[layer].get(),
       row->workspace.epsilon_handle.get()},
      {handle(row, "hidden_b"), handle(row, "mlp_norm")}, &error);
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" uint32_t tq_decoder_resident_htp_silu_multiply(
    uint32_t rows, char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr) return reject(error_message, error_message_bytes, error);
  const uint32_t status = execute(row, kGraphNames[6],
                                  {handle(row, "gate"), handle(row, "up")},
                                  {handle(row, "gated")}, &error);
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" uint32_t tq_decoder_resident_htp_mlp_residual(
    uint32_t rows, char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr) return reject(error_message, error_message_bytes, error);
  const uint32_t status = execute(
      row, kGraphNames[7], {handle(row, "hidden_b"), handle(row, "down")},
      {handle(row, "hidden_a")}, &error);
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" uint32_t tq_decoder_resident_htp_final_norm(
    uint32_t rows, char* error_message, uint64_t error_message_bytes) {
  write_error(error_message, error_message_bytes, "");
  std::string error;
  RowSession* row = row_session(rows, &error);
  if (row == nullptr) return reject(error_message, error_message_bytes, error);
  const uint32_t status = execute(
      row, kGraphNames[0],
      {handle(row, "hidden_a"), row->workspace.final_norm_handle.get(),
       row->workspace.epsilon_handle.get()},
      {handle(row, "final_norm")}, &error);
  if (status != TQ_STATUS_OK)
    return reject(error_message, error_message_bytes, error, status);
  return status;
}

extern "C" void tq_decoder_resident_htp_counters(
    TqDecoderResidentCounters* counters) {
  if (counters != nullptr) *counters = g_counters.value;
}

extern "C" void tq_decoder_resident_htp_timings(uint64_t* graph_execute_ns) {
  if (graph_execute_ns != nullptr)
    *graph_execute_ns = g_counters.graph_execute_ns;
}

extern "C" void tq_decoder_resident_htp_reset_counters(void) {
  const uint64_t sessions = g_counters.value.sessions_created;
  const uint64_t workspaces = g_counters.value.workspaces_created;
  const uint64_t registrations =
      g_counters.value.persistent_mem_registrations;
  g_counters = Counters{};
  g_counters.value.sessions_created = sessions;
  g_counters.value.workspaces_created = workspaces;
  g_counters.value.persistent_mem_registrations = registrations;
}

extern "C" void tq_decoder_resident_htp_shutdown(void) {
  try {
    reset_state(true);
  } catch (...) {
  }
}
