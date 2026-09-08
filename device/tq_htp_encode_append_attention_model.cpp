// One QNN graph / one custom op for one decoder layer's TQ4
// Encode-and-Append + direct-packed online-softmax Attention.
#include "QnnModel.hpp"
#include "QnnOpDef.h"

#include <string>
#include <vector>

#ifndef TQ_FUSED_ROWS
#define TQ_FUSED_ROWS 1
#endif
#ifndef TQ_FUSED_QUERY_HEADS
#define TQ_FUSED_QUERY_HEADS 32
#endif
#ifndef TQ_FUSED_KV_HEADS
#define TQ_FUSED_KV_HEADS 8
#endif
#ifndef TQ_FUSED_HEAD_DIM
#define TQ_FUSED_HEAD_DIM 128
#endif
#ifndef TQ_FUSED_MAX_TOKENS
#define TQ_FUSED_MAX_TOKENS 128
#endif

#define DO_GRAPH_NODE_VALIDATIONS 1
using namespace qnn_wrapper_api;

namespace {
Qnn_Tensor_t tensor(const char* name, Qnn_TensorType_t type,
                    Qnn_DataType_t dtype, uint32_t* dimensions) {
  Qnn_QuantizeParams_t quant = {
      QNN_DEFINITION_UNDEFINED, QNN_QUANTIZATION_ENCODING_UNDEFINED,
      {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}};
  if (dtype == QNN_DATATYPE_UFIXED_POINT_8) {
    quant = {QNN_DEFINITION_DEFINED, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
             {.scaleOffsetEncoding = {.scale = 1.0f, .offset = 0}}};
  }
  return (Qnn_Tensor_t){
      .version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0,
             .name = name,
             .type = type,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
             .dataType = dtype,
             .quantizeParams = quant,
             .rank = 4,
             .dimensions = dimensions,
             .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}};
}
}  // namespace

extern "C" {
QNN_API ModelError_t QnnModel_composeGraphs(
    Qnn_BackendHandle_t backendHandle, QNN_INTERFACE_VER_TYPE interface,
    Qnn_ContextHandle_t contextHandle,
    const GraphConfigInfo_t** graphsConfigInfo,
    const uint32_t numGraphsConfigInfo, GraphInfoPtr_t** graphsInfo,
    uint32_t* numGraphsInfo, bool debug, QnnLog_Callback_t logCallback,
    QnnLog_Level_t maxLogLevel) {
  ModelError_t error = MODEL_NO_ERROR;
  QnnModel model;
  const QnnGraph_Config_t** graphConfigs = nullptr;
  constexpr char graph_name[] = "tq_encode_append_attention_tq4_graph";
  VALIDATE(getQnnGraphConfigFromInfo(graph_name, graphsConfigInfo,
                                     numGraphsConfigInfo, graphConfigs),
           error);
  VALIDATE(model.initialize(backendHandle, interface, contextHandle, graph_name,
                            debug, DO_GRAPH_NODE_VALIDATIONS, graphConfigs),
           error);

  static uint32_t query_dims[] = {1, TQ_FUSED_ROWS, TQ_FUSED_QUERY_HEADS,
                                  TQ_FUSED_HEAD_DIM};
  static uint32_t kv_new_dims[] = {1, TQ_FUSED_ROWS, TQ_FUSED_KV_HEADS,
                                   TQ_FUSED_HEAD_DIM};
  static uint32_t sign_dims[] = {1, 1, 1, TQ_FUSED_HEAD_DIM};
  static uint32_t codebook_dims[] = {1, 1, 1, 16};
  static uint32_t scalar_dims[] = {1, 1, 1, 1};
  static uint32_t packed_dims[] = {1, TQ_FUSED_KV_HEADS,
                                   TQ_FUSED_MAX_TOKENS,
                                   TQ_FUSED_HEAD_DIM / 2};
  static uint32_t norm_dims[] = {1, TQ_FUSED_KV_HEADS,
                                 TQ_FUSED_MAX_TOKENS, 1};
  static_assert(TQ_FUSED_KV_HEADS == 8, "split-current TQ4 op requires eight KV heads");
  static uint32_t current_packed_dims[] = {1, 1, TQ_FUSED_ROWS, TQ_FUSED_HEAD_DIM / 2};
  static uint32_t current_norm_dims[] = {1, 1, TQ_FUSED_ROWS, 1};

  VALIDATE(model.addTensor("query", tensor("query", QNN_TENSOR_TYPE_APP_WRITE,
                                            QNN_DATATYPE_FLOAT_32, query_dims)), error);
  VALIDATE(model.addTensor("key", tensor("key", QNN_TENSOR_TYPE_APP_WRITE,
                                          QNN_DATATYPE_FLOAT_32, kv_new_dims)), error);
  VALIDATE(model.addTensor("value", tensor("value", QNN_TENSOR_TYPE_APP_WRITE,
                                            QNN_DATATYPE_FLOAT_32, kv_new_dims)), error);
  for (const char* name : {"past_packed_k", "past_packed_v"}) {
    VALIDATE(model.addTensor(name, tensor(name, QNN_TENSOR_TYPE_APP_WRITE,
        QNN_DATATYPE_UFIXED_POINT_8, packed_dims)), error);
  }
  for (const char* name : {"past_norm_k", "past_norm_v"}) {
    VALIDATE(model.addTensor(name, tensor(name, QNN_TENSOR_TYPE_APP_WRITE,
        QNN_DATATYPE_FLOAT_16, norm_dims)), error);
  }
  static const char* transform_names[] = {
      "k_signs_in", "k_signs_out", "k_codebook",
      "v_signs_in", "v_signs_out", "v_codebook"};
  for (uint32_t index = 0; index < 6; ++index) {
    VALIDATE(model.addTensor(
                 transform_names[index],
                 tensor(transform_names[index], QNN_TENSOR_TYPE_APP_WRITE,
                        QNN_DATATYPE_FLOAT_32,
                        index % 3 == 2 ? codebook_dims : sign_dims)),
             error);
  }
  for (const char* name : {"position", "sequence_length",
                           "query_head_selector"}) {
    VALIDATE(model.addTensor(name, tensor(name, QNN_TENSOR_TYPE_APP_WRITE,
                                          QNN_DATATYPE_INT_32, scalar_dims)), error);
  }

  const char* inputs[] = {
      "query", "key", "value", "past_packed_k", "past_packed_v",
      "past_norm_k", "past_norm_v", "k_signs_in", "k_signs_out", "k_codebook",
      "v_signs_in", "v_signs_out", "v_codebook", "position",
      "sequence_length", "query_head_selector"};
  // Only fully overwritten current slots are graph outputs. QNN is free to
  // materialize output buffers; old cache/tail bytes are never copied back.
  std::vector<std::string> names;
  std::vector<Qnn_Tensor_t> outputs;
  names.reserve(32);
  outputs.reserve(33);
  for (const char* plane : {"packed_k", "packed_v", "norm_k", "norm_v"}) {
    const bool packed = plane[0] == 'p';
    for (uint32_t head = 0; head < 8; ++head) {
      names.push_back(std::string("current_") + plane + "_h00" + std::to_string(head));
      outputs.push_back(tensor(names.back().c_str(), QNN_TENSOR_TYPE_APP_READ,
          packed ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16,
          packed ? current_packed_dims : current_norm_dims));
    }
  }
  outputs.push_back(tensor("context", QNN_TENSOR_TYPE_APP_READ,
                           QNN_DATATYPE_FLOAT_32, query_dims));
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "tq_fused_ea_attention",
                         "examples.OpPackage", "TqEncodeAppendAttentionTq4Chunk",
                         nullptr, 0, inputs, 16, outputs.data(), 33), error);
  QnnModel* models[] = {&model};
  VALIDATE(getGraphInfoFromModels(*models, 1, graphsInfo), error);
  *numGraphsInfo = 1;
  return error;
}

QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs,
                                              uint32_t count) {
  return qnn_wrapper_api::freeGraphsInfo(graphs, count);
}
}
