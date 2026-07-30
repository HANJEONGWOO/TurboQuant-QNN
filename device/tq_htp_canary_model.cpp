//==============================================================================
// Phase-3 3A canary QNN model: a single custom op node
//   examples.OpPackage / "Relu"  (NOT qti.aisw/Relu)
// One APP_WRITE input -> custom Relu -> one APP_READ output.
// Used only to prove that the V81 custom op-package registers and executes on
// the S26 HTP. Removing the V81 package must make this model fail to prepare
// (negative control), because no built-in impl exists for examples.OpPackage.
//==============================================================================
#include "QnnModel.hpp"
#include "QnnOpDef.h"

#define DO_GRAPH_NODE_VALIDATIONS 1
using namespace qnn_wrapper_api;

extern "C" {
QNN_API
ModelError_t QnnModel_composeGraphs(Qnn_BackendHandle_t backendHandle,
                                    QNN_INTERFACE_VER_TYPE interface,
                                    Qnn_ContextHandle_t contextHandle,
                                    const GraphConfigInfo_t** graphsConfigInfo,
                                    const uint32_t numGraphsConfigInfo,
                                    GraphInfoPtr_t** graphsInfo,
                                    uint32_t* numGraphsInfo,
                                    bool debug,
                                    QnnLog_Callback_t logCallback,
                                    QnnLog_Level_t maxLogLevel) {
  ModelError_t err = MODEL_NO_ERROR;

  QnnModel canaryModel;
  const QnnGraph_Config_t** graphConfigs = nullptr;
  VALIDATE(getQnnGraphConfigFromInfo(
               "canary_graph", graphsConfigInfo, numGraphsConfigInfo, graphConfigs),
           err);
  VALIDATE(canaryModel.initialize(backendHandle, interface, contextHandle,
                                  "canary_graph", debug, DO_GRAPH_NODE_VALIDATIONS,
                                  graphConfigs),
           err);

  // ---- input tensor (application writes) ----
  uint32_t dimensions_input_0[] = {1, 1, 1, 8};
  VALIDATE(canaryModel.addTensor(
               "input_0",
               (Qnn_Tensor_t){
                   .version = QNN_TENSOR_VERSION_1,
                   .v1      = {.id             = 0,
                              .name           = "input_0",
                              .type           = QNN_TENSOR_TYPE_APP_WRITE,
                              .dataFormat     = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
                              .dataType       = QNN_DATATYPE_FLOAT_32,
                              .quantizeParams = {QNN_DEFINITION_UNDEFINED,
                                                 QNN_QUANTIZATION_ENCODING_UNDEFINED,
                                                 {.scaleOffsetEncoding = {.scale  = 0.0f,
                                                                          .offset = 0}}},
                              .rank           = 4,
                              .dimensions     = dimensions_input_0,
                              .memType        = QNN_TENSORMEMTYPE_RAW,
                              .clientBuf      = {.data = nullptr, .dataSize = 0}}}),
           err);

  // ---- custom Relu node: examples.OpPackage/Relu ----
  const char* inputs_canary_relu[]      = {"input_0"};
  uint32_t    dimensions_output_0[]     = {1, 1, 1, 8};
  Qnn_Tensor_t outputs_canary_relu[]    = {(Qnn_Tensor_t){
      .version = QNN_TENSOR_VERSION_1,
      .v1      = {.id             = 0,
                 .name           = "output_0",
                 .type           = QNN_TENSOR_TYPE_APP_READ,
                 .dataFormat     = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
                 .dataType       = QNN_DATATYPE_FLOAT_32,
                 .quantizeParams = {QNN_DEFINITION_UNDEFINED,
                                    QNN_QUANTIZATION_ENCODING_UNDEFINED,
                                    {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
                 .rank           = 4,
                 .dimensions     = dimensions_output_0,
                 .memType        = QNN_TENSORMEMTYPE_RAW,
                 .clientBuf      = {.data = nullptr, .dataSize = 0}}}};
  VALIDATE(canaryModel.addNode(QNN_OPCONFIG_VERSION_1,     // Op_Config version
                               "canary_relu",              // node name
                               "examples.OpPackage",       // CUSTOM package name
                               "Relu",                     // op type
                               nullptr,                    // params
                               0,                          // num params
                               inputs_canary_relu,         // input tensor names
                               1,                          // num inputs
                               outputs_canary_relu,        // output tensors
                               1),                         // num outputs
           err);

  QnnModel* models[] = {&canaryModel};
  VALIDATE(getGraphInfoFromModels(*models, 1, graphsInfo), err);
  *numGraphsInfo = 1;
  return err;
}

QNN_API
ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs, uint32_t numGraphsInfo) {
  return qnn_wrapper_api::freeGraphsInfo(graphs, numGraphsInfo);
}
}  // extern "C"
