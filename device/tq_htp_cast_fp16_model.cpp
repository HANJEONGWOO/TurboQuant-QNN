// fp32 -> fp16 Cast: proves HTP fp16 rounding == CPU float_to_half (RNE).
#include "QnnModel.hpp"
#include "QnnOpDef.h"
#define DO_GRAPH_NODE_VALIDATIONS 1
using namespace qnn_wrapper_api;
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
  VALIDATE(getQnnGraphConfigFromInfo("cast_graph", graphsConfigInfo,
                                     numGraphsConfigInfo, graphConfigs), err);
  VALIDATE(model.initialize(backendHandle, interface, contextHandle, "cast_graph",
                            debug, DO_GRAPH_NODE_VALIDATIONS, graphConfigs), err);
  uint32_t dims[] = {1, 1, 1, 7672};
  VALIDATE(model.addTensor("in_fp32", (Qnn_Tensor_t){
      .version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0, .name = "in_fp32", .type = QNN_TENSOR_TYPE_APP_WRITE,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
             .dataType = QNN_DATATYPE_FLOAT_32,
             .quantizeParams = {QNN_DEFINITION_UNDEFINED,
                                QNN_QUANTIZATION_ENCODING_UNDEFINED,
                                {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
             .rank = 4, .dimensions = dims, .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}}), err);
  const char* ins[] = {"in_fp32"};
  Qnn_Tensor_t outs[] = {(Qnn_Tensor_t){
      .version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0, .name = "out_fp16", .type = QNN_TENSOR_TYPE_APP_READ,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
             .dataType = QNN_DATATYPE_FLOAT_16,
             .quantizeParams = {QNN_DEFINITION_UNDEFINED,
                                QNN_QUANTIZATION_ENCODING_UNDEFINED,
                                {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
             .rank = 4, .dimensions = dims, .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}}};
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "cast_node", "qti.aisw", "Cast",
                         nullptr, 0, ins, 1, outs, 1), err);
  QnnModel* models[] = {&model};
  VALIDATE(getGraphInfoFromModels(*models, 1, graphsInfo), err);
  *numGraphsInfo = 1;
  return err;
}
QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs, uint32_t n) {
  return qnn_wrapper_api::freeGraphsInfo(graphs, n);
}
}
