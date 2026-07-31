// Single-node graph: examples.OpPackage::TqKvAppendTq4.
//   inputs : values[1,1,R,128] fp32, signs_in[1,1,1,128] fp32,
//            signs_out[1,1,1,128] fp32, codebook[1,1,1,16] fp32   (all APP_WRITE)
//   outputs: packed[1,1,R,64] ufixed8, norm[1,1,R,1] fp16          (APP_READ)
// R = TQ_MODEL_ROWS (1 decode / 16 prefill). head_dim = 128.
#include "QnnModel.hpp"
#include "QnnOpDef.h"
#ifndef TQ_MODEL_ROWS
#define TQ_MODEL_ROWS 1
#endif
#define DO_GRAPH_NODE_VALIDATIONS 1
using namespace qnn_wrapper_api;

static Qnn_Tensor_t f32_in(const char* name, uint32_t* dims, uint32_t rank) {
  return (Qnn_Tensor_t){.version = QNN_TENSOR_VERSION_1,
    .v1 = {.id = 0, .name = name, .type = QNN_TENSOR_TYPE_APP_WRITE,
           .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER, .dataType = QNN_DATATYPE_FLOAT_32,
           .quantizeParams = {QNN_DEFINITION_UNDEFINED, QNN_QUANTIZATION_ENCODING_UNDEFINED,
                              {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
           .rank = rank, .dimensions = dims, .memType = QNN_TENSORMEMTYPE_RAW,
           .clientBuf = {.data = nullptr, .dataSize = 0}}};
}

extern "C" {
QNN_API ModelError_t QnnModel_composeGraphs(
    Qnn_BackendHandle_t backendHandle, QNN_INTERFACE_VER_TYPE interface,
    Qnn_ContextHandle_t contextHandle, const GraphConfigInfo_t** graphsConfigInfo,
    const uint32_t numGraphsConfigInfo, GraphInfoPtr_t** graphsInfo,
    uint32_t* numGraphsInfo, bool debug, QnnLog_Callback_t logCallback,
    QnnLog_Level_t maxLogLevel) {
  ModelError_t err = MODEL_NO_ERROR;
  QnnModel model;
  const QnnGraph_Config_t** graphConfigs = nullptr;
  VALIDATE(getQnnGraphConfigFromInfo("tq4_graph", graphsConfigInfo, numGraphsConfigInfo, graphConfigs), err);
  VALIDATE(model.initialize(backendHandle, interface, contextHandle, "tq4_graph", debug,
                            DO_GRAPH_NODE_VALIDATIONS, graphConfigs), err);
  static uint32_t d_val[]  = {1, 1, TQ_MODEL_ROWS, 128};
  static uint32_t d_sig[]  = {1, 1, 1, 128};
  static uint32_t d_cb[]   = {1, 1, 1, 16};
  static uint32_t d_pack[] = {1, 1, TQ_MODEL_ROWS, 64};
  static uint32_t d_norm[] = {1, 1, TQ_MODEL_ROWS, 1};
  VALIDATE(model.addTensor("values",    f32_in("values", d_val, 4)), err);
  VALIDATE(model.addTensor("signs_in",  f32_in("signs_in", d_sig, 4)), err);
  VALIDATE(model.addTensor("signs_out", f32_in("signs_out", d_sig, 4)), err);
  VALIDATE(model.addTensor("codebook",  f32_in("codebook", d_cb, 4)), err);

  const char* ins[] = {"values", "signs_in", "signs_out", "codebook"};
  Qnn_Tensor_t outs[] = {
    (Qnn_Tensor_t){.version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0, .name = "packed", .type = QNN_TENSOR_TYPE_APP_READ,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER, .dataType = QNN_DATATYPE_UFIXED_POINT_8,
             .quantizeParams = {QNN_DEFINITION_DEFINED, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
                                {.scaleOffsetEncoding = {.scale = 1.0f, .offset = 0}}},
             .rank = 4, .dimensions = d_pack, .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}},
    (Qnn_Tensor_t){.version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0, .name = "norm", .type = QNN_TENSOR_TYPE_APP_READ,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER, .dataType = QNN_DATATYPE_FLOAT_16,
             .quantizeParams = {QNN_DEFINITION_UNDEFINED, QNN_QUANTIZATION_ENCODING_UNDEFINED,
                                {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
             .rank = 4, .dimensions = d_norm, .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}}};
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "tq4_node", "examples.OpPackage",
                         "TqKvAppendTq4", nullptr, 0, ins, 4, outs, 2), err);
  QnnModel* models[] = {&model};
  VALIDATE(getGraphInfoFromModels(*models, 1, graphsInfo), err);
  *numGraphsInfo = 1;
  return err;
}
QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs, uint32_t n) {
  return qnn_wrapper_api::freeGraphsInfo(graphs, n);
}
}
