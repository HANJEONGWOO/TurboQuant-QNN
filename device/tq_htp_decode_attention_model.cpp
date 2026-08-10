// Single-node Phase-4 foundation graph.  One graphExecute consumes all query
// heads for one layer while K/V remain in full persistent planes.
#include "QnnModel.hpp"
#include "QnnOpDef.h"

#ifndef TQ_ATTN_TQ4
#define TQ_ATTN_TQ4 0
#endif
#ifndef TQ_ATTN_ROWS
#define TQ_ATTN_ROWS 1
#endif
#ifndef TQ_ATTN_LAYERS
#define TQ_ATTN_LAYERS 2
#endif
#ifndef TQ_ATTN_QUERY_HEADS
#define TQ_ATTN_QUERY_HEADS 4
#endif
#ifndef TQ_ATTN_KV_HEADS
#define TQ_ATTN_KV_HEADS 2
#endif
#ifndef TQ_ATTN_HEAD_DIM
#define TQ_ATTN_HEAD_DIM 128
#endif
#ifndef TQ_ATTN_MAX_TOKENS
#define TQ_ATTN_MAX_TOKENS 64
#endif

#define DO_GRAPH_NODE_VALIDATIONS 1
using namespace qnn_wrapper_api;

namespace {

Qnn_Tensor_t input_tensor(const char* name, Qnn_DataType_t dtype,
                          uint32_t* dimensions, uint32_t rank) {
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
             .type = QNN_TENSOR_TYPE_APP_WRITE,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
             .dataType = dtype,
             .quantizeParams = quant,
             .rank = rank,
             .dimensions = dimensions,
             .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}};
}

Qnn_Tensor_t output_tensor(const char* name, uint32_t* dimensions) {
  return (Qnn_Tensor_t){
      .version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0,
             .name = name,
             .type = QNN_TENSOR_TYPE_APP_READ,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
             .dataType = QNN_DATATYPE_FLOAT_32,
             .quantizeParams =
                 {QNN_DEFINITION_UNDEFINED,
                  QNN_QUANTIZATION_ENCODING_UNDEFINED,
                  {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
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
#if TQ_ATTN_TQ4
  const char* graph_name = "tq_attention_tq4_graph";
  const char* op_name = "TqDecodeAttentionTq4";
#else
  const char* graph_name = "tq_attention_fp16_graph";
  const char* op_name = "TqDecodeAttentionFp16";
#endif
  VALIDATE(getQnnGraphConfigFromInfo(graph_name, graphsConfigInfo,
                                     numGraphsConfigInfo, graphConfigs),
           error);
  VALIDATE(model.initialize(backendHandle, interface, contextHandle, graph_name,
                            debug, DO_GRAPH_NODE_VALIDATIONS, graphConfigs),
           error);

  static uint32_t query_dims[] = {1, TQ_ATTN_ROWS, TQ_ATTN_QUERY_HEADS,
                                  TQ_ATTN_HEAD_DIM};
  static uint32_t scalar_dims[] = {1, 1, 1, 1};
  static uint32_t signs_dims[] = {1, 1, 1, TQ_ATTN_HEAD_DIM};
  static uint32_t codebook_dims[] = {1, 1, 1, 16};
#if TQ_ATTN_TQ4
  static uint32_t packed_dims[] = {TQ_ATTN_LAYERS, TQ_ATTN_KV_HEADS,
                                   TQ_ATTN_MAX_TOKENS,
                                   TQ_ATTN_HEAD_DIM / 2};
  static uint32_t norm_dims[] = {TQ_ATTN_LAYERS, TQ_ATTN_KV_HEADS,
                                 TQ_ATTN_MAX_TOKENS, 1};
#else
  static uint32_t packed_dims[] = {TQ_ATTN_LAYERS, TQ_ATTN_KV_HEADS,
                                   TQ_ATTN_MAX_TOKENS, TQ_ATTN_HEAD_DIM};
#endif

  VALIDATE(model.addTensor(
               "query", input_tensor("query", QNN_DATATYPE_FLOAT_32,
                                      query_dims, 4)),
           error);
#if TQ_ATTN_TQ4
  VALIDATE(model.addTensor(
               "packed_k", input_tensor("packed_k",
                                         QNN_DATATYPE_UFIXED_POINT_8,
                                         packed_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "packed_v", input_tensor("packed_v",
                                         QNN_DATATYPE_UFIXED_POINT_8,
                                         packed_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "k_metadata", input_tensor("k_metadata",
                                           QNN_DATATYPE_FLOAT_16,
                                           norm_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "v_metadata", input_tensor("v_metadata",
                                           QNN_DATATYPE_FLOAT_16,
                                           norm_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "k_signs_in", input_tensor("k_signs_in",
                                           QNN_DATATYPE_FLOAT_32,
                                           signs_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "k_signs_out", input_tensor("k_signs_out",
                                            QNN_DATATYPE_FLOAT_32,
                                            signs_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "k_codebook", input_tensor("k_codebook",
                                           QNN_DATATYPE_FLOAT_32,
                                           codebook_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "v_signs_in", input_tensor("v_signs_in",
                                           QNN_DATATYPE_FLOAT_32,
                                           signs_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "v_signs_out", input_tensor("v_signs_out",
                                            QNN_DATATYPE_FLOAT_32,
                                            signs_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "v_codebook", input_tensor("v_codebook",
                                           QNN_DATATYPE_FLOAT_32,
                                           codebook_dims, 4)),
           error);
#else
  VALIDATE(model.addTensor(
               "packed_k", input_tensor("packed_k", QNN_DATATYPE_FLOAT_16,
                                         packed_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "packed_v", input_tensor("packed_v", QNN_DATATYPE_FLOAT_16,
                                         packed_dims, 4)),
           error);
#endif
  VALIDATE(model.addTensor(
               "layer", input_tensor("layer", QNN_DATATYPE_INT_32,
                                      scalar_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "query_position",
               input_tensor("query_position", QNN_DATATYPE_INT_32,
                            scalar_dims, 4)),
           error);
  VALIDATE(model.addTensor(
               "sequence_length",
               input_tensor("sequence_length", QNN_DATATYPE_INT_32,
                            scalar_dims, 4)),
           error);

#if TQ_ATTN_TQ4
  const char* inputs[] = {
      "query",       "packed_k",   "packed_v",   "k_metadata",
      "v_metadata",  "k_signs_in", "k_signs_out", "k_codebook",
      "v_signs_in",  "v_signs_out", "v_codebook", "layer",
      "query_position", "sequence_length"};
  constexpr uint32_t input_count = 14;
#else
  const char* inputs[] = {"query", "packed_k", "packed_v", "layer",
                          "query_position", "sequence_length"};
  constexpr uint32_t input_count = 6;
#endif
  Qnn_Tensor_t outputs[] = {output_tensor("context", query_dims)};
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "tq_attention_node",
                         "examples.OpPackage", op_name, nullptr, 0, inputs,
                         input_count, outputs, 1),
           error);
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
