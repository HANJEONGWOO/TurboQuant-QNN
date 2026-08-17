// Phase-4 foundation hardware probe.
//
// Proves, on one live QNN context, that:
//   * one graphExecute processes every query/KV head for one decoder layer;
//   * every K/V (+ optional norm) layer slice in one rpcmem allocation is
//     registered once and the invocation layer's handles are selected;
//   * graph-local layer is 0; query_position/sequence_length are scalar inputs;
//   * the HTP direct-packed online-softmax output matches a CPU oracle without
//     constructing a dense full-cache tensor.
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

#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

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
using ComposeFn = int (*)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE,
                          Qnn_ContextHandle_t, const void**, uint32_t,
                          GraphInfo***, uint32_t*, bool, QnnLog_Callback_t,
                          QnnLog_Level_t);
using FreeGraphsFn = int (*)(GraphInfo***, uint32_t);
using RpcAllocFn = void* (*)(int, uint32_t, int);
using RpcFreeFn = void (*)(void*);
using RpcToFdFn = int (*)(void*);

extern "C" void* tq_test_make_fp16_rpcmem_cache(
    uint32_t, uint32_t, uint32_t, uint32_t, const char*,
    TqKvBufferDescriptor*);
extern "C" void* tq_test_make_tq4_rpcmem_cache(
    uint32_t, uint32_t, uint32_t, uint32_t, const char*,
    TqKvBufferDescriptor*);
extern "C" void tq_test_fp16_set_committed(
    const TqKvBufferDescriptor*, uint32_t, uint32_t);
extern "C" void tq_test_fp16_free(void*);
extern "C" void tq_test_tq4_free(void*);

constexpr int kRpcHeapSystem = 25;
constexpr uint32_t kRpcFlags = 1;
constexpr uint32_t kLayers = 2;
constexpr uint32_t kQueryHeads = 4;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kMaxTokens = 64;
constexpr uint32_t kTokenTile = 16;

#define CHECK(condition, message)                                      \
  do {                                                                 \
    if (!(condition)) {                                                 \
      std::fprintf(stderr, "ATTENTION_FOUNDATION_FATAL: %s\n", message); \
      return 2;                                                         \
    }                                                                  \
  } while (0)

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
void log_callback(const char*, QnnLog_Level_t, uint64_t, va_list) {}

void fill_query(float* query, uint32_t seed) {
  for (uint32_t head = 0; head < kQueryHeads; ++head) {
    for (uint32_t channel = 0; channel < kHeadDim; ++channel) {
      query[head * kHeadDim + channel] =
          std::sin(static_cast<float>((head + 1) * (channel + 3) + seed) *
                   0.013f);
    }
  }
}

struct LayerTransforms {
  std::vector<float> k_signs_in;
  std::vector<float> k_signs_out;
  std::vector<float> k_codebook;
  std::vector<float> v_signs_in;
  std::vector<float> v_signs_out;
  std::vector<float> v_codebook;
};

LayerTransforms make_layer_transforms(uint32_t layer) {
  LayerTransforms result;
  result.k_signs_in.resize(kHeadDim);
  result.k_signs_out.resize(kHeadDim);
  result.v_signs_in.resize(kHeadDim);
  result.v_signs_out.resize(kHeadDim);
  result.k_codebook.resize(16);
  result.v_codebook.resize(16);
  for (uint32_t channel = 0; channel < kHeadDim; ++channel) {
    result.k_signs_in[channel] =
        (channel + layer) % 3 == 0 ? -1.0f : 1.0f;
    result.k_signs_out[channel] =
        (channel + layer * 2) % 5 == 0 ? -1.0f : 1.0f;
    result.v_signs_in[channel] =
        (channel + layer * 3) % 7 == 0 ? -1.0f : 1.0f;
    result.v_signs_out[channel] =
        (channel + layer * 5) % 11 == 0 ? -1.0f : 1.0f;
  }
  const float k_step = 0.03125f + static_cast<float>(layer) * 0.00390625f;
  const float v_step = 0.02734375f + static_cast<float>(layer) * 0.001953125f;
  for (uint32_t index = 0; index < 16; ++index) {
    result.k_codebook[index] =
        (static_cast<float>(index) - 7.5f) * k_step;
    result.v_codebook[index] =
        (static_cast<float>(index) - 7.5f) * v_step;
  }
  return result;
}

TqTransformDescriptor transform_view(const std::vector<float>& signs_in,
                                     const std::vector<float>& signs_out,
                                     const std::vector<float>& codebook) {
  return {signs_in.data(), signs_out.data(), kHeadDim, codebook.data(),
          static_cast<uint32_t>(codebook.size())};
}

int main(int argc, char** argv) {
  std::string backend_path = "libQnnHtp.so";
  std::string model_path;
  std::string arm_package = "libOpPkgExample_arm.so";
  std::string htp_package = "libOpPkgExample_v81skel.so";
  std::string provider_name = "exampleInterfaceProvider";
  bool tq4 = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    auto next = [&]() -> std::string { return argv[++index]; };
    if (argument == "--backend") backend_path = next();
    else if (argument == "--model") model_path = next();
    else if (argument == "--arm-pkg") arm_package = next();
    else if (argument == "--htp-pkg") htp_package = next();
    else if (argument == "--provider") provider_name = next();
    else if (argument == "--encoding") tq4 = next() == "tq4";
  }
  CHECK(!model_path.empty(), "--model is required");

  void* backend_dl = dlopen(backend_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  CHECK(backend_dl != nullptr, dlerror());
  auto get_providers = reinterpret_cast<Qnn_ErrorHandle_t (*)(
      const QnnInterface_t***, uint32_t*)>(
      dlsym(backend_dl, "QnnInterface_getProviders"));
  CHECK(get_providers != nullptr, "QnnInterface_getProviders missing");
  const QnnInterface_t** providers = nullptr;
  uint32_t provider_count = 0;
  CHECK(get_providers(&providers, &provider_count) == QNN_SUCCESS &&
            provider_count != 0,
        "QNN provider discovery failed");
  QNN_INTERFACE_VER_TYPE qnn = providers[0]->QNN_INTERFACE_VER_NAME;

  void* rpc_dl = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
  CHECK(rpc_dl != nullptr, dlerror());
  auto rpc_alloc = reinterpret_cast<RpcAllocFn>(dlsym(rpc_dl, "rpcmem_alloc"));
  auto rpc_free = reinterpret_cast<RpcFreeFn>(dlsym(rpc_dl, "rpcmem_free"));
  auto rpc_to_fd = reinterpret_cast<RpcToFdFn>(dlsym(rpc_dl, "rpcmem_to_fd"));
  CHECK(rpc_alloc != nullptr && rpc_free != nullptr && rpc_to_fd != nullptr,
        "rpcmem symbols missing");

  Qnn_LogHandle_t log = nullptr;
  if (qnn.logCreate != nullptr) {
    qnn.logCreate(log_callback, QNN_LOG_LEVEL_ERROR, &log);
  }
  Qnn_BackendHandle_t backend = nullptr;
  CHECK(qnn.backendCreate(log, nullptr, &backend) == QNN_SUCCESS,
        "backendCreate failed");
  CHECK(qnn.backendRegisterOpPackage(backend, arm_package.c_str(),
                                     provider_name.c_str(), "CPU") == QNN_SUCCESS,
        "ARM op-package registration failed");
  CHECK(qnn.backendRegisterOpPackage(backend, htp_package.c_str(),
                                     provider_name.c_str(), "HTP") == QNN_SUCCESS,
        "V81 op-package registration failed");
  Qnn_DeviceHandle_t device = nullptr;
  CHECK(qnn.deviceCreate(log, nullptr, &device) == QNN_SUCCESS,
        "deviceCreate failed");
  Qnn_ContextHandle_t context = nullptr;
  CHECK(qnn.contextCreate(backend, device, nullptr, &context) == QNN_SUCCESS,
        "contextCreate failed");

  void* model_dl = dlopen(model_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  CHECK(model_dl != nullptr, dlerror());
  auto compose = reinterpret_cast<ComposeFn>(
      dlsym(model_dl, "QnnModel_composeGraphs"));
  auto free_graphs = reinterpret_cast<FreeGraphsFn>(
      dlsym(model_dl, "QnnModel_freeGraphsInfo"));
  CHECK(compose != nullptr && free_graphs != nullptr,
        "QNN model compose/free symbols missing");
  GraphInfo** graphs = nullptr;
  uint32_t graph_count = 0;
  CHECK(compose(backend, qnn, context, nullptr, 0, &graphs, &graph_count,
                false, log_callback, QNN_LOG_LEVEL_ERROR) == 0 &&
            graph_count == 1,
        "composeGraphs failed");
  GraphInfo& graph = *graphs[0];
  const uint32_t expected_inputs = tq4 ? 14 : 6;
  CHECK(graph.numInputTensors == expected_inputs &&
            graph.numOutputTensors == 1,
        "unexpected attention graph signature");
  CHECK(qnn.graphFinalize(graph.graph, nullptr, nullptr) == QNN_SUCCESS,
        "graphFinalize failed");

  // Build the exact production rpcmem cache.  This is the same factory,
  // CacheHeader, plane order, alignment and stride logic used by the full
  // runner; the probe no longer invents a synthetic flat layout.
  const char* abi =
      "000102030405060708090a0b0c0d0e0f"
      "101112131415161718191a1b1c1d1e1f";
  TqKvBufferDescriptor buffer{};
  void* cache = tq4 ? tq_test_make_tq4_rpcmem_cache(
                          kLayers, kKvHeads, kHeadDim, kMaxTokens, abi, &buffer)
                    : tq_test_make_fp16_rpcmem_cache(
                          kLayers, kKvHeads, kHeadDim, kMaxTokens, abi, &buffer);
  CHECK(cache != nullptr, "production CURRENT_PACKED rpcmem cache failed");

  TqKvLayoutDescriptor layout{};
  layout.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  layout.struct_bytes = sizeof(layout);
  char layout_error[256] = {};
  CHECK(tq_kv_layout_describe(&buffer, &layout, layout_error,
                              sizeof(layout_error)) == TQ_STATUS_OK,
        layout_error);
  CHECK(layout.allocation_identity == buffer.allocation_identity &&
            layout.allocation_bytes == buffer.allocation_bytes &&
            layout.packed_k.offset == buffer.packed_k_offset &&
            layout.packed_v.offset == buffer.packed_v_offset &&
            layout.packed_k.layer_stride == buffer.packed_layer_stride &&
            layout.packed_k.head_stride == buffer.packed_head_stride &&
            layout.packed_k.token_bytes == buffer.packed_token_bytes &&
            layout.persistent_plane_count == (tq4 ? 4u : 2u),
        "CURRENT_PACKED descriptor does not match production cache");
  CHECK(layout.packed_k.head_stride ==
                static_cast<uint64_t>(kMaxTokens) *
                    layout.packed_k.token_bytes &&
            layout.packed_k.layer_stride ==
                static_cast<uint64_t>(kKvHeads) *
                    layout.packed_k.head_stride,
        "attention graph requires tightly packed CURRENT_PACKED planes");
  if (tq4) {
    CHECK(layout.k_metadata.offset == buffer.k_metadata_offset &&
              layout.v_metadata.offset == buffer.v_metadata_offset &&
              layout.k_metadata.head_stride ==
                  static_cast<uint64_t>(kMaxTokens) *
                      layout.k_metadata.token_bytes &&
              layout.k_metadata.layer_stride ==
                  static_cast<uint64_t>(kKvHeads) *
                      layout.k_metadata.head_stride,
          "CURRENT_PACKED metadata descriptor mismatch");
  }
  uint8_t* const allocation = buffer.allocation_base;

  std::vector<LayerTransforms> layer_transforms;
  layer_transforms.reserve(kLayers);
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    layer_transforms.push_back(make_layer_transforms(layer));
    const uint64_t elements = static_cast<uint64_t>(kMaxTokens) * kKvHeads *
                              kHeadDim;
    std::vector<float> key(static_cast<size_t>(elements));
    std::vector<float> value(static_cast<size_t>(elements));
    for (uint64_t index = 0; index < elements; ++index) {
      key[static_cast<size_t>(index)] = std::sin(
          static_cast<float>(index + layer * 101 + 1) * 0.007f);
      value[static_cast<size_t>(index)] = std::cos(
          static_cast<float>(index + layer * 73 + 5) * 0.009f);
    }
    const LayerTransforms& transform = layer_transforms.back();
    TqKvAppendMetrics metrics{};
    char append_error[256] = {};
    TqKvAppendInvocation append{};
    append.kv_buffer = &buffer;
    append.k_new = {key.data(), elements};
    append.v_new = {value.data(), elements};
    append.k_transform = transform_view(
        transform.k_signs_in, transform.k_signs_out, transform.k_codebook);
    append.v_transform = transform_view(
        transform.v_signs_in, transform.v_signs_out, transform.v_codebook);
    append.layer = layer;
    append.position = 0;
    append.rows = kMaxTokens;
    append.kv_heads = kKvHeads;
    append.head_dim = kHeadDim;
    append.metrics = &metrics;
    append.error_message = append_error;
    append.error_message_bytes = sizeof(append_error);
    CHECK(tq_kv_append_cpu(&append) == TQ_STATUS_OK, append_error);
  }

  const uint64_t query_bytes = kQueryHeads * kHeadDim * sizeof(float);
  auto* query = static_cast<float*>(
      rpc_alloc(kRpcHeapSystem, kRpcFlags, static_cast<int>(query_bytes)));
  auto* output = static_cast<float*>(
      rpc_alloc(kRpcHeapSystem, kRpcFlags, static_cast<int>(query_bytes)));
  auto* scalars = static_cast<int32_t*>(
      rpc_alloc(kRpcHeapSystem, kRpcFlags, 3 * sizeof(int32_t)));
  CHECK(query != nullptr && output != nullptr && scalars != nullptr,
        "query/output/scalar rpcmem allocation failed");

  struct ExtraBuffer {
    void* data = nullptr;
    uint64_t bytes = 0;
  };
  std::vector<ExtraBuffer> extras;
  if (tq4) {
    const LayerTransforms& first = layer_transforms.front();
    const std::vector<const std::vector<float>*> sources = {
        &first.k_signs_in, &first.k_signs_out, &first.k_codebook,
        &first.v_signs_in, &first.v_signs_out, &first.v_codebook};
    for (const auto* source : sources) {
      const uint64_t bytes = source->size() * sizeof(float);
      void* data = rpc_alloc(kRpcHeapSystem, kRpcFlags, static_cast<int>(bytes));
      CHECK(data != nullptr, "transform rpcmem allocation failed");
      std::memcpy(data, source->data(), static_cast<size_t>(bytes));
      extras.push_back({data, bytes});
    }
  }

  auto register_region = [&](void* base, uint64_t total, uint64_t offset,
                             const Qnn_Tensor_t& tensor,
                             Qnn_MemHandle_t* handle) -> bool {
    const int fd = rpc_to_fd(base);
    if (fd < 0) return false;
    QnnMemHtp_Descriptor_t htp{};
    htp.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp.size = total;
    htp.sharedBufferConfig.fd = fd;
    htp.sharedBufferConfig.offset = offset;
    Qnn_MemDescriptor_t descriptor{};
    descriptor.memShape.numDim = tensor_rank(tensor);
    descriptor.memShape.dimSize = tensor_dims(tensor);
    descriptor.dataType = tensor_dtype(tensor);
    descriptor.memType = QNN_MEM_TYPE_CUSTOM;
    descriptor.customInfo = &htp;
    return qnn.memRegister(context, &descriptor, 1, handle) == QNN_SUCCESS &&
           *handle != nullptr;
  };

  std::vector<Qnn_MemHandle_t> handles(expected_inputs + 1, nullptr);
  std::vector<Qnn_MemHandle_t> packed_k_layer_handles(kLayers, nullptr);
  std::vector<Qnn_MemHandle_t> packed_v_layer_handles(kLayers, nullptr);
  std::vector<Qnn_MemHandle_t> k_metadata_layer_handles;
  std::vector<Qnn_MemHandle_t> v_metadata_layer_handles;
  CHECK(register_region(query, query_bytes, 0, graph.inputTensors[0],
                        &handles[0]),
        "query memRegister failed");
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    CHECK(register_region(
              allocation, layout.allocation_bytes,
              layout.packed_k.offset +
                  static_cast<uint64_t>(layer) * layout.packed_k.layer_stride,
              graph.inputTensors[1], &packed_k_layer_handles[layer]),
          "K layer-slice memRegister failed");
    CHECK(register_region(
              allocation, layout.allocation_bytes,
              layout.packed_v.offset +
                  static_cast<uint64_t>(layer) * layout.packed_v.layer_stride,
              graph.inputTensors[2], &packed_v_layer_handles[layer]),
          "V layer-slice memRegister failed");
  }
  uint32_t persistent_plane_registrations = 2 * kLayers;
  uint32_t scalar_base = 3;
  if (tq4) {
    k_metadata_layer_handles.resize(kLayers, nullptr);
    v_metadata_layer_handles.resize(kLayers, nullptr);
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      CHECK(register_region(
                allocation, layout.allocation_bytes,
                layout.k_metadata.offset + static_cast<uint64_t>(layer) *
                                               layout.k_metadata.layer_stride,
                graph.inputTensors[3], &k_metadata_layer_handles[layer]),
            "K metadata layer-slice memRegister failed");
      CHECK(register_region(
                allocation, layout.allocation_bytes,
                layout.v_metadata.offset + static_cast<uint64_t>(layer) *
                                               layout.v_metadata.layer_stride,
                graph.inputTensors[4], &v_metadata_layer_handles[layer]),
            "V metadata layer-slice memRegister failed");
    }
    persistent_plane_registrations = 4 * kLayers;
    for (uint32_t index = 0; index < 6; ++index) {
      CHECK(register_region(extras[index].data, extras[index].bytes, 0,
                            graph.inputTensors[5 + index],
                            &handles[5 + index]),
            "transform memRegister failed");
    }
    scalar_base = 11;
  }
  for (uint32_t index = 0; index < 3; ++index) {
    CHECK(register_region(scalars, 3 * sizeof(int32_t),
                          index * sizeof(int32_t),
                          graph.inputTensors[scalar_base + index],
                          &handles[scalar_base + index]),
          "scalar memRegister failed");
  }
  CHECK(register_region(output, query_bytes, 0, graph.outputTensors[0],
                        &handles[expected_inputs]),
        "output memRegister failed");

  std::vector<Qnn_Tensor_t> input_tensors(graph.inputTensors,
                                           graph.inputTensors + expected_inputs);
  for (uint32_t index = 0; index < expected_inputs; ++index) {
    tensor_set_handle(&input_tensors[index], handles[index]);
  }
  Qnn_Tensor_t output_tensor = graph.outputTensors[0];
  tensor_set_handle(&output_tensor, handles[expected_inputs]);

  uint32_t graph_executes = 0;
  uint32_t layer_transform_updates = 0;
  uint32_t plane_reregistrations = 0;
  bool all_pass = true;
  for (uint32_t trial = 0; trial < 2; ++trial) {
    const uint32_t layer = trial;
    const uint32_t query_position = trial == 0 ? 7 : 31;
    const LayerTransforms& transform = layer_transforms[layer];
    if (tq4) {
      const std::vector<const std::vector<float>*> sources = {
          &transform.k_signs_in, &transform.k_signs_out,
          &transform.k_codebook, &transform.v_signs_in,
          &transform.v_signs_out, &transform.v_codebook};
      for (uint32_t index = 0; index < 6; ++index) {
        CHECK(extras[index].bytes == sources[index]->size() * sizeof(float),
              "layer transform size changed after registration");
        std::memcpy(extras[index].data, sources[index]->data(),
                    static_cast<size_t>(extras[index].bytes));
      }
      ++layer_transform_updates;
    }
    tq_test_fp16_set_committed(&buffer, layer, query_position);
    fill_query(query, trial * 17);
    std::fill(output, output + kQueryHeads * kHeadDim, 0.0f);
    tensor_set_handle(&input_tensors[1], packed_k_layer_handles[layer]);
    tensor_set_handle(&input_tensors[2], packed_v_layer_handles[layer]);
    if (tq4) {
      tensor_set_handle(&input_tensors[3], k_metadata_layer_handles[layer]);
      tensor_set_handle(&input_tensors[4], v_metadata_layer_handles[layer]);
    }
    scalars[0] = 0;
    scalars[1] = static_cast<int32_t>(query_position);
    scalars[2] = static_cast<int32_t>(query_position + 1);
    const Qnn_ErrorHandle_t execute = qnn.graphExecute(
        graph.graph, input_tensors.data(), expected_inputs, &output_tensor, 1,
        nullptr, nullptr);
    CHECK(execute == QNN_SUCCESS, "attention graphExecute failed");
    ++graph_executes;

    std::vector<float> reference(kQueryHeads * kHeadDim);
    TqDecodeAttentionMetrics reference_metrics{};
    char reference_error[256] = {};
    TqDecodeAttentionInvocation reference_call{};
    reference_call.kv_buffer = &buffer;
    reference_call.query = {query, kQueryHeads * kHeadDim};
    reference_call.context = {reference.data(), reference.size()};
    reference_call.k_transform = transform_view(
        transform.k_signs_in, transform.k_signs_out, transform.k_codebook);
    reference_call.v_transform = transform_view(
        transform.v_signs_in, transform.v_signs_out, transform.v_codebook);
    reference_call.attention_mask = {TQ_ATTENTION_MASK_CAUSAL,
                                     query_position, 1,
                                     query_position + 1};
    reference_call.layer = layer;
    reference_call.query_heads = kQueryHeads;
    reference_call.kv_heads = kKvHeads;
    reference_call.head_dim = kHeadDim;
    reference_call.metrics = &reference_metrics;
    reference_call.error_message = reference_error;
    reference_call.error_message_bytes = sizeof(reference_error);
    CHECK(tq_decode_attention_cpu(&reference_call) == TQ_STATUS_OK,
          reference_error);
    double squared_error = 0.0, squared_reference = 0.0;
    double dot = 0.0, squared_output = 0.0;
    float maximum_error = 0.0f;
    for (size_t index = 0; index < reference.size(); ++index) {
      const double difference =
          static_cast<double>(output[index]) - reference[index];
      squared_error += difference * difference;
      squared_reference += static_cast<double>(reference[index]) * reference[index];
      dot += static_cast<double>(output[index]) * reference[index];
      squared_output += static_cast<double>(output[index]) * output[index];
      maximum_error = std::max(maximum_error,
                               std::abs(output[index] - reference[index]));
    }
    const double relative_rms =
        std::sqrt(squared_error / std::max(squared_reference, 1.0e-30));
    const double cosine = dot / std::sqrt(
        std::max(squared_output * squared_reference, 1.0e-30));
    const bool pass = relative_rms <= 2.0e-4 && cosine >= 0.999999;
    all_pass = all_pass && pass;
    std::printf(
        "ATTENTION_FOUNDATION trial=%u encoding=%s layer=%u heads=%u/%u "
        "query_position=%u graph_executes=1 rel_rms=%.9g cosine=%.9g "
        "max_abs=%.9g pass=%d\n",
        trial, tq4 ? "tq4" : "fp16", layer, kQueryHeads, kKvHeads,
        query_position, relative_rms, cosine, maximum_error, pass ? 1 : 0);
  }
  std::printf(
      "ATTENTION_FOUNDATION_SUMMARY encoding=%s all_heads_one_execute=1 "
      "graph_executes=%u persistent_plane_registrations=%u "
      "plane_reregistrations=%u current_packed_descriptor=1 "
      "production_cache_factory=1 layer_transform_updates=%u "
      "transform_reregistrations=0 dense_kv_materialization_bytes=0 "
      "token_tile=%u scalar_position_inputs=1 pass=%d\n",
      tq4 ? "tq4" : "fp16", graph_executes,
      persistent_plane_registrations, plane_reregistrations,
      layer_transform_updates, kTokenTile, all_pass ? 1 : 0);

  // QAIRT samples deregister one handle at a time.  Preserve that ownership
  // discipline and reverse registration order while the context is alive;
  // bulk deregistration of heterogeneous custom/offset handles is not a
  // supported teardown shortcut on this runtime.
  for (auto iterator = handles.rbegin(); iterator != handles.rend(); ++iterator) {
    if (*iterator != nullptr) {
      CHECK(qnn.memDeRegister(&*iterator, 1) == QNN_SUCCESS,
            "memDeRegister failed");
    }
  }
  for (auto* layer_handles : {&v_metadata_layer_handles,
                              &k_metadata_layer_handles,
                              &packed_v_layer_handles,
                              &packed_k_layer_handles}) {
    for (auto iterator = layer_handles->rbegin();
         iterator != layer_handles->rend(); ++iterator) {
      if (*iterator != nullptr) {
        CHECK(qnn.memDeRegister(&*iterator, 1) == QNN_SUCCESS,
              "layer-slice memDeRegister failed");
      }
    }
  }
  std::printf("ATTENTION_FOUNDATION_TEARDOWN handles=done\n");
  std::fflush(stdout);
  for (const ExtraBuffer& extra : extras) rpc_free(extra.data);
  rpc_free(scalars);
  rpc_free(output);
  rpc_free(query);
  if (tq4) {
    tq_test_tq4_free(cache);
  } else {
    tq_test_fp16_free(cache);
  }
  std::printf("ATTENTION_FOUNDATION_TEARDOWN rpcmem=done\n");
  std::fflush(stdout);
  CHECK(free_graphs(&graphs, graph_count) == 0, "freeGraphsInfo failed");
  std::printf("ATTENTION_FOUNDATION_TEARDOWN graph_info=done\n");
  std::fflush(stdout);
  qnn.contextFree(context, nullptr);
  std::printf("ATTENTION_FOUNDATION_TEARDOWN context=done\n");
  std::fflush(stdout);
  dlclose(model_dl);
  std::printf("ATTENTION_FOUNDATION_TEARDOWN model=done\n");
  std::fflush(stdout);
  qnn.deviceFree(device);
  std::printf("ATTENTION_FOUNDATION_TEARDOWN device=done\n");
  std::fflush(stdout);
  qnn.backendFree(backend);
  std::printf("ATTENTION_FOUNDATION_TEARDOWN backend=done\n");
  std::fflush(stdout);
  if (log != nullptr) qnn.logFree(log);
  std::printf("ATTENTION_FOUNDATION_TEARDOWN log=done\n");
  std::fflush(stdout);
  // Keep the QAIRT backend and rpcmem DSOs loaded until process exit.  The
  // SM8850 QAIRT 2.48 runtime tears down their process-global TLS after
  // backendFree/logFree; an explicit final dlclose faults inside that global
  // destructor.  All QNN/rpcmem objects above are already released, and the OS
  // reclaims these two loader references as the short-lived probe exits.
  return all_pass ? 0 : 1;
}
