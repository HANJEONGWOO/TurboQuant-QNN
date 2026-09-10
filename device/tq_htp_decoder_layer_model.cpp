// Offline composition of one complete decoder layer.  Weights are read only
// during context generation; the deployed context contains all static tensors.
#include "QnnModel.hpp"
#include "QnnOpDef.h"

#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace qnn_wrapper_api;

#ifndef TQ_LAYER_SPLIT_KV_OPS
#define TQ_LAYER_SPLIT_KV_OPS 0
#endif

namespace {
std::map<std::string, std::vector<char>> static_buffers;

Qnn_Tensor_t tensor(const char* name, Qnn_TensorType_t type,
                    Qnn_DataType_t dtype, uint32_t* dims, uint32_t rank) {
  Qnn_Tensor_t value = QNN_TENSOR_INIT;
  value.version = QNN_TENSOR_VERSION_1;
  value.v1.name = name;
  value.v1.type = type;
  value.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
  value.v1.dataType = dtype;
  value.v1.rank = rank;
  value.v1.dimensions = dims;
  value.v1.memType = QNN_TENSORMEMTYPE_RAW;
  if (type == QNN_TENSOR_TYPE_APP_WRITE || type == QNN_TENSOR_TYPE_APP_READ) {
    value.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    value.v1.memHandle = nullptr;
  }
  if (dtype == QNN_DATATYPE_UFIXED_POINT_8) {
    value.v1.quantizeParams = {
        QNN_DEFINITION_DEFINED, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
        {.scaleOffsetEncoding = {.scale = 1.0f, .offset = 0}}};
  }
  return value;
}

Qnn_TensorType_t intermediate(bool exposed = false) {
  return (exposed || TQ_LAYER_DEBUG) ? QNN_TENSOR_TYPE_APP_READ
                                    : QNN_TENSOR_TYPE_NATIVE;
}

ModelError_t add_static(QnnModel& model, const char* name, Qnn_DataType_t dtype,
                        uint32_t* dims, uint32_t rank, uint32_t bytes) {
  const char* directory = std::getenv("TQ_DECODER_LAYER_STATIC_DIR");
  if (directory == nullptr) return MODEL_TENSOR_ERROR;
  auto& data = static_buffers[name];
  data.resize(bytes);
  std::ifstream file(std::string(directory) + "/" + TQ_LAYER_GRAPH_NAME +
                         "/" + name + ".raw",
                     std::ios::binary);
  if (!file.read(data.data(), bytes) || file.peek() != EOF) {
    return MODEL_TENSOR_ERROR;
  }
  Qnn_Tensor_t value = tensor(name, QNN_TENSOR_TYPE_STATIC, dtype, dims, rank);
  value.v1.clientBuf = {data.data(), bytes};
  return model.addTensor(name, value);
}
}  // namespace

extern "C" {
QNN_API ModelError_t QnnModel_composeGraphs(
    Qnn_BackendHandle_t backend, QNN_INTERFACE_VER_TYPE interface,
    Qnn_ContextHandle_t context, const GraphConfigInfo_t** config_info,
    const uint32_t config_count, GraphInfoPtr_t** graphs, uint32_t* graph_count,
    bool, QnnLog_Callback_t, QnnLog_Level_t) {
  ModelError_t error = MODEL_NO_ERROR;
  QnnModel model;
  const QnnGraph_Config_t** configs = nullptr;
  VALIDATE(getQnnGraphConfigFromInfo(TQ_LAYER_GRAPH_NAME, config_info,
                                    config_count, configs), error);
  VALIDATE(model.initialize(backend, interface, context, TQ_LAYER_GRAPH_NAME,
                            false, true, configs), error);
  constexpr uint32_t R = TQ_LAYER_ROWS;
  constexpr uint32_t H = TQ_LAYER_HIDDEN;
  constexpr uint32_t I = TQ_LAYER_INTERMEDIATE;
  constexpr uint32_t Q = TQ_LAYER_QUERY_HEADS;
  constexpr uint32_t K = TQ_LAYER_KV_HEADS;
  constexpr uint32_t D = TQ_LAYER_HEAD_DIM;
  static_assert(K == 8, "minimal split-KV decoder layer requires 8 KV heads");
  uint32_t hidden[] = {1, 1, R, H};
  uint32_t query[] = {1, R, Q, D};
  uint32_t kv[] = {1, R, K, D};
  uint32_t mlp[] = {1, 1, R, I};
  uint32_t hidden_weight[] = {1, 1, 1, H};
  uint32_t head_weight[] = {1, 1, 1, D};
  uint32_t frequency[] = {1, 1, 1, D / 2};
  uint32_t codebook[] = {1, 1, 1, 16};
  uint32_t scalar[] = {1, 1, 1, 1};
  uint32_t past_packed[] = {1, K, TQ_LAYER_CAPACITY, D / 2};
  uint32_t past_norm[] = {1, K, TQ_LAYER_CAPACITY, 1};
  uint32_t current_packed[] = {1, 1, R, D / 2};
  uint32_t current_norm[] = {1, 1, R, 1};

  VALIDATE(model.addTensor("hidden_in", tensor("hidden_in",
      QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32, hidden, 4)), error);
  for (const char* name : {"past_packed_k", "past_packed_v"}) {
    VALIDATE(model.addTensor(name, tensor(name, QNN_TENSOR_TYPE_APP_WRITE,
        QNN_DATATYPE_UFIXED_POINT_8, past_packed, 4)), error);
  }
  for (const char* name : {"past_norm_k", "past_norm_v"}) {
    VALIDATE(model.addTensor(name, tensor(name, QNN_TENSOR_TYPE_APP_WRITE,
        QNN_DATATYPE_FLOAT_16, past_norm, 4)), error);
  }
  for (const char* name : {"position", "sequence_length"}) {
    VALIDATE(model.addTensor(name, tensor(name, QNN_TENSOR_TYPE_APP_WRITE,
        QNN_DATATYPE_INT_32, scalar, 4)), error);
  }
  for (const char* name : {"input_norm", "post_norm"}) {
    VALIDATE(add_static(model, name, QNN_DATATYPE_FLOAT_32,
                         hidden_weight, 4, H * 4), error);
  }
  for (const char* name : {"q_norm", "k_norm", "key_signs_in",
                           "key_signs_out", "value_signs_in",
                           "value_signs_out"}) {
    VALIDATE(add_static(model, name, QNN_DATATYPE_FLOAT_32,
                         head_weight, 4, D * 4), error);
  }
  VALIDATE(add_static(model, "codebook", QNN_DATATYPE_FLOAT_32,
                       codebook, 4, 16 * 4), error);
  VALIDATE(add_static(model, "inverse_frequency", QNN_DATATYPE_FLOAT_32,
                       frequency, 4, D / 2 * 4), error);
  VALIDATE(add_static(model, "epsilon", QNN_DATATYPE_FLOAT_32,
                       scalar, 4, 4), error);
  for (const char* name : {"query_head_selector"}) {
    VALIDATE(add_static(model, name, QNN_DATATYPE_INT_32, scalar, 4, 4), error);
  }

  auto custom = [&](const char* name, const char* op,
                     std::vector<const char*> inputs,
                     std::vector<Qnn_Tensor_t> outputs) -> ModelError_t {
    return model.addNode(QNN_OPCONFIG_VERSION_1, name, "examples.OpPackage",
                         op, nullptr, 0, inputs.data(),
                         static_cast<uint32_t>(inputs.size()), outputs.data(),
                         static_cast<uint32_t>(outputs.size()));
  };
  auto reshape = [&](const char* input, const char* output,
                      uint32_t* dims, uint32_t rank) -> ModelError_t {
    const char* inputs[] = {input};
    Qnn_Tensor_t outputs[] = {tensor(output, QNN_TENSOR_TYPE_NATIVE,
                                    QNN_DATATYPE_FLOAT_16, dims, rank)};
    return model.addNode(QNN_OPCONFIG_VERSION_1, output, "qti.aisw",
                         "Reshape", nullptr, 0, inputs, 1, outputs, 1);
  };
  auto fc = [&](const char* input, const char* name, const char* weight_name,
                 uint32_t in_channels, uint32_t out_channels) -> ModelError_t {
    uint32_t weight_dims[] = {out_channels, in_channels};
    ModelError_t result = add_static(model, weight_name, QNN_DATATYPE_FLOAT_16,
                                     weight_dims, 2,
                                     out_channels * in_channels * 2);
    if (result != MODEL_NO_ERROR) return result;
    uint32_t output_dims[] = {R, out_channels};
    const char* inputs[] = {input, weight_name};
    Qnn_Tensor_t outputs[] = {tensor(name, intermediate(),
                                    QNN_DATATYPE_FLOAT_16, output_dims, 2)};
    return model.addNode(QNN_OPCONFIG_VERSION_1, name, "qti.aisw",
                         "FullyConnected", nullptr, 0, inputs, 2, outputs, 1);
  };

  VALIDATE(custom("attention_norm_node", "TqDecoderRmsNorm",
      {"hidden_in", "input_norm", "epsilon"},
      {tensor("attention_norm", intermediate(), QNN_DATATYPE_FLOAT_16,
               hidden, 4)}), error);
  uint32_t hidden2[] = {R, H};
  VALIDATE(reshape("attention_norm", "attention_norm_2d", hidden2, 2), error);
  VALIDATE(fc("attention_norm_2d", "q_proj", "q_weight", H, Q * D), error);
  VALIDATE(fc("attention_norm_2d", "k_proj", "k_weight", H, K * D), error);
  VALIDATE(fc("attention_norm_2d", "v_proj", "v_weight", H, K * D), error);
  VALIDATE(reshape("q_proj", "q_proj_4d", query, 4), error);
  VALIDATE(reshape("k_proj", "k_proj_4d", kv, 4), error);
  VALIDATE(reshape("v_proj", "v_proj_4d", kv, 4), error);
  VALIDATE(custom("q_rope", "TqDecoderHeadNormRope",
      {"q_proj_4d", "q_norm", "inverse_frequency", "position", "epsilon"},
      {tensor("query", intermediate(true), QNN_DATATYPE_FLOAT_32, query, 4)}),
      error);
  VALIDATE(custom("k_rope", "TqDecoderHeadNormRope",
      {"k_proj_4d", "k_norm", "inverse_frequency", "position", "epsilon"},
      {tensor("key", intermediate(), QNN_DATATYPE_FLOAT_32, kv, 4)}), error);
  VALIDATE(custom("v_cast", "TqDecoderCastF16F32", {"v_proj_4d"},
      {tensor("value", intermediate(), QNN_DATATYPE_FLOAT_32, kv, 4)}), error);
  // Each output covers exactly one newly appended head/chunk slot. No graph
  // output contains old cache bytes, so QNN may stage outputs without damaging
  // previously committed tokens or requiring input/output pointer aliasing.
  std::vector<std::string> chunk_names;
  std::vector<Qnn_Tensor_t> chunk_outputs;
  chunk_names.reserve(4 * K);
  chunk_outputs.reserve(4 * K + 1);
  for (const char* plane : {"packed_k", "packed_v", "norm_k", "norm_v"}) {
    const bool packed = plane[0] == 'p';
    for (uint32_t head = 0; head < K; ++head) {
      chunk_names.push_back(std::string("current_") + plane + "_h00" +
                             std::to_string(head));
      chunk_outputs.push_back(tensor(chunk_names.back().c_str(),
          QNN_TENSOR_TYPE_APP_READ,
          packed ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16,
          packed ? current_packed : current_norm, 4));
    }
  }
#if TQ_LAYER_SPLIT_KV_OPS
  VALIDATE(custom("encode_append", "TqKvEncodeAppendAllHeadTq4",
      {"key", "value", "key_signs_in", "key_signs_out", "codebook",
       "value_signs_in", "value_signs_out", "codebook", "position"},
      chunk_outputs), error);
  // Real tensor edges enforce encode -> attention ordering. Past planes stay
  // read-only; never rely on overlapping app buffers to express dependencies.
  std::vector<const char*> attention_inputs = {
      "query", "past_packed_k", "past_packed_v", "past_norm_k", "past_norm_v",
      "key_signs_in", "key_signs_out", "codebook", "value_signs_in",
      "value_signs_out", "codebook", "position", "sequence_length",
      "query_head_selector"};
  for (const auto& name : chunk_names) attention_inputs.push_back(name.c_str());
  VALIDATE(custom("attention", "TqDecodeAttentionTq4Chunk", attention_inputs,
      {tensor("attention_context", intermediate(true), QNN_DATATYPE_FLOAT_32,
              query, 4)}), error);
#else
  chunk_outputs.push_back(tensor("attention_context", intermediate(true),
                                  QNN_DATATYPE_FLOAT_32, query, 4));
  VALIDATE(custom("encode_attention", "TqEncodeAppendAttentionTq4Chunk",
      {"query", "key", "value", "past_packed_k", "past_packed_v",
       "past_norm_k", "past_norm_v", "key_signs_in", "key_signs_out",
       "codebook", "value_signs_in", "value_signs_out", "codebook",
       "position", "sequence_length", "query_head_selector"},
      chunk_outputs), error);
#endif
  VALIDATE(custom("context_cast", "TqDecoderCastF32F16", {"attention_context"},
      {tensor("context_f16", intermediate(), QNN_DATATYPE_FLOAT_16, query, 4)}),
      error);
  uint32_t context2[] = {R, Q * D};
  VALIDATE(reshape("context_f16", "context_2d", context2, 2), error);
  VALIDATE(fc("context_2d", "o_proj", "o_weight", Q * D, H), error);
  VALIDATE(reshape("o_proj", "o_proj_4d", hidden, 4), error);
  VALIDATE(custom("residual_norm", "TqDecoderResidualRmsNorm",
      {"hidden_in", "o_proj_4d", "post_norm", "epsilon"},
      {tensor("residual", intermediate(), QNN_DATATYPE_FLOAT_32, hidden, 4),
       tensor("mlp_norm", intermediate(), QNN_DATATYPE_FLOAT_16, hidden, 4)}),
      error);
  VALIDATE(reshape("mlp_norm", "mlp_norm_2d", hidden2, 2), error);
  VALIDATE(fc("mlp_norm_2d", "gate_proj", "gate_weight", H, I), error);
  VALIDATE(fc("mlp_norm_2d", "up_proj", "up_weight", H, I), error);
  VALIDATE(reshape("gate_proj", "gate_proj_4d", mlp, 4), error);
  VALIDATE(reshape("up_proj", "up_proj_4d", mlp, 4), error);
  VALIDATE(custom("silu_multiply", "TqDecoderSiluMultiply",
      {"gate_proj_4d", "up_proj_4d"},
      {tensor("gated", intermediate(), QNN_DATATYPE_FLOAT_16, mlp, 4)}), error);
  uint32_t mlp2[] = {R, I};
  VALIDATE(reshape("gated", "gated_2d", mlp2, 2), error);
  VALIDATE(fc("gated_2d", "down_proj", "down_weight", I, H), error);
  VALIDATE(reshape("down_proj", "down_proj_4d", hidden, 4), error);
  VALIDATE(custom("output_residual", "TqDecoderResidual",
      {"residual", "down_proj_4d"},
      {tensor("hidden_out", QNN_TENSOR_TYPE_APP_READ,
               QNN_DATATYPE_FLOAT_32, hidden, 4)}), error);
  QnnModel* models[] = {&model};
  VALIDATE(getGraphInfoFromModels(*models, 1, graphs), error);
  *graph_count = 1;
  return error;
}

QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs,
                                            uint32_t count) {
  static_buffers.clear();
  return qnn_wrapper_api::freeGraphsInfo(graphs, count);
}
}  // extern "C"
