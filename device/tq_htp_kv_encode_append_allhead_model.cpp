// One QNN graph containing one all-KV-head Encode-and-Append custom op.
#include "QnnModel.hpp"
#include "QnnOpDef.h"

#ifndef TQ_EA_TQ4
#define TQ_EA_TQ4 0
#endif
#ifndef TQ_EA_ROWS
#define TQ_EA_ROWS 1
#endif
#ifndef TQ_EA_KV_HEADS
#define TQ_EA_KV_HEADS 8
#endif
#ifndef TQ_EA_HEAD_DIM
#define TQ_EA_HEAD_DIM 128
#endif
#ifndef TQ_EA_MAX_TOKENS
#define TQ_EA_MAX_TOKENS 1024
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
  const char* graph_name = TQ_EA_TQ4 ? "tqea_allhead_tq4_graph"
                                      : "tqea_allhead_fp16_graph";
  VALIDATE(getQnnGraphConfigFromInfo(graph_name, graphsConfigInfo,
                                     numGraphsConfigInfo, graphConfigs),
           error);
  VALIDATE(model.initialize(backendHandle, interface, contextHandle, graph_name,
                            debug, DO_GRAPH_NODE_VALIDATIONS, graphConfigs),
           error);

  static uint32_t value_dims[] = {1, TQ_EA_ROWS, TQ_EA_KV_HEADS,
                                  TQ_EA_HEAD_DIM};
  static uint32_t sign_dims[] = {1, 1, 1, TQ_EA_HEAD_DIM};
  static uint32_t codebook_dims[] = {1, 1, 1, 16};
  static uint32_t scalar_dims[] = {1, 1, 1, 1};
  static_assert(TQ_EA_KV_HEADS == 8, "all-head slot ABI requires eight KV heads");
  static uint32_t packed_dims[] = {
      1, 1, TQ_EA_ROWS,
      TQ_EA_TQ4 ? TQ_EA_HEAD_DIM / 2 : TQ_EA_HEAD_DIM};
  static uint32_t norm_dims[] = {1, 1, TQ_EA_ROWS, 1};
#define TQ_APPEND_HEAD_NAMES(prefix) \
  prefix "_h0", prefix "_h1", prefix "_h2", prefix "_h3", \
  prefix "_h4", prefix "_h5", prefix "_h6", prefix "_h7"
  static const char* output_names[] = {
      TQ_APPEND_HEAD_NAMES("packed_k"), TQ_APPEND_HEAD_NAMES("packed_v"),
      TQ_APPEND_HEAD_NAMES("norm_k"), TQ_APPEND_HEAD_NAMES("norm_v")};
#undef TQ_APPEND_HEAD_NAMES
  constexpr uint32_t output_count = TQ_EA_TQ4 ? 32u : 16u;
  Qnn_Tensor_t outputs[output_count];
  for (uint32_t index = 0; index < output_count; ++index) {
    const bool norm = index >= 16;
    outputs[index] = tensor(
        output_names[index], QNN_TENSOR_TYPE_APP_READ,
        TQ_EA_TQ4 && !norm ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16,
        norm ? norm_dims : packed_dims);
  }

  VALIDATE(model.addTensor(
               "key", tensor("key", QNN_TENSOR_TYPE_APP_WRITE,
                             QNN_DATATYPE_FLOAT_32, value_dims)),
           error);
  VALIDATE(model.addTensor(
               "value", tensor("value", QNN_TENSOR_TYPE_APP_WRITE,
                               QNN_DATATYPE_FLOAT_32, value_dims)),
           error);
#if TQ_EA_TQ4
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
#endif
  VALIDATE(model.addTensor(
               "position", tensor("position", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_INT_32, scalar_dims)),
           error);

#if TQ_EA_TQ4
  const char* inputs[] = {
      "key", "value", "k_signs_in", "k_signs_out", "k_codebook",
      "v_signs_in", "v_signs_out", "v_codebook", "position"};
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "tqea_allhead",
                         "examples.OpPackage", "TqKvEncodeAppendAllHeadTq4",
                         nullptr, 0, inputs, 9, outputs, output_count),
           error);
#else
  const char* inputs[] = {"key", "value", "position"};
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "tqea_allhead",
                         "examples.OpPackage", "TqKvEncodeAppendAllHeadFp16",
                         nullptr, 0, inputs, 3, outputs, output_count),
           error);
#endif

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
