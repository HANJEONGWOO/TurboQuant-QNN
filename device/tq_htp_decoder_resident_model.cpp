// Fixed-shape Phase-5 decoder glue graphs.  The model contains only the
// repeated non-linear operations that surround the existing offline-built
// FullyConnected graphs; all application tensors are bound to one rpcmem
// workspace by tq_decoder_resident_htp.cpp.
#include "QnnModel.hpp"
#include "QnnOpDef.h"

#ifndef TQ_DECODER_ROWS
#define TQ_DECODER_ROWS 1
#endif
#ifndef TQ_DECODER_HIDDEN
#define TQ_DECODER_HIDDEN 2560
#endif
#ifndef TQ_DECODER_INTERMEDIATE
#define TQ_DECODER_INTERMEDIATE 9728
#endif
#ifndef TQ_DECODER_QUERY_HEADS
#define TQ_DECODER_QUERY_HEADS 32
#endif
#ifndef TQ_DECODER_KV_HEADS
#define TQ_DECODER_KV_HEADS 8
#endif
#ifndef TQ_DECODER_HEAD_DIM
#define TQ_DECODER_HEAD_DIM 128
#endif

#define DO_GRAPH_NODE_VALIDATIONS 1
using namespace qnn_wrapper_api;

namespace {

Qnn_Tensor_t tensor(const char* name, Qnn_TensorType_t type,
                    Qnn_DataType_t dtype, uint32_t* dimensions,
                    uint32_t rank) {
  return (Qnn_Tensor_t){
      .version = QNN_TENSOR_VERSION_1,
      .v1 = {.id = 0,
             .name = name,
             .type = type,
             .dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
             .dataType = dtype,
             .quantizeParams =
                 {QNN_DEFINITION_UNDEFINED,
                  QNN_QUANTIZATION_ENCODING_UNDEFINED,
                  {.scaleOffsetEncoding = {.scale = 0.0f, .offset = 0}}},
             .rank = rank,
             .dimensions = dimensions,
             .memType = QNN_TENSORMEMTYPE_RAW,
             .clientBuf = {.data = nullptr, .dataSize = 0}}};
}

ModelError_t initialize_model(
    QnnModel* model, const char* graph_name, Qnn_BackendHandle_t backend,
    QNN_INTERFACE_VER_TYPE interface, Qnn_ContextHandle_t context,
    const GraphConfigInfo_t** graph_configs, uint32_t graph_config_count,
    bool debug) {
  ModelError_t error = MODEL_NO_ERROR;
  const QnnGraph_Config_t** configs = nullptr;
  VALIDATE(getQnnGraphConfigFromInfo(graph_name, graph_configs,
                                     graph_config_count, configs),
           error);
  VALIDATE(model->initialize(backend, interface, context, graph_name, debug,
                             DO_GRAPH_NODE_VALIDATIONS, configs),
           error);
  return error;
}

}  // namespace

extern "C" {
QNN_API ModelError_t QnnModel_composeGraphs(
    Qnn_BackendHandle_t backend, QNN_INTERFACE_VER_TYPE interface,
    Qnn_ContextHandle_t context,
    const GraphConfigInfo_t** graph_config_info,
    const uint32_t graph_config_count, GraphInfoPtr_t** graph_info,
    uint32_t* graph_count, bool debug, QnnLog_Callback_t,
    QnnLog_Level_t) {
  ModelError_t error = MODEL_NO_ERROR;
  constexpr uint32_t kGraphCount = 8;
  QnnModel models[kGraphCount];
  const char* names[kGraphCount] = {
      "tq_decoder_rmsnorm",       "tq_decoder_q_rope",
      "tq_decoder_k_rope",        "tq_decoder_v_cast",
      "tq_decoder_context_cast",  "tq_decoder_residual_rmsnorm",
      "tq_decoder_silu_multiply", "tq_decoder_residual"};
  for (uint32_t index = 0; index < kGraphCount; ++index) {
    VALIDATE(initialize_model(&models[index], names[index], backend, interface,
                              context, graph_config_info, graph_config_count,
                              debug),
             error);
  }

  static uint32_t hidden_dims[] = {1, 1, TQ_DECODER_ROWS,
                                   TQ_DECODER_HIDDEN};
  static uint32_t q_dims[] = {1, TQ_DECODER_ROWS, TQ_DECODER_QUERY_HEADS,
                              TQ_DECODER_HEAD_DIM};
  static uint32_t kv_dims[] = {1, TQ_DECODER_ROWS, TQ_DECODER_KV_HEADS,
                               TQ_DECODER_HEAD_DIM};
  static uint32_t intermediate_dims[] = {1, 1, TQ_DECODER_ROWS,
                                         TQ_DECODER_INTERMEDIATE};
  static uint32_t hidden_weight_dims[] = {1, 1, 1, TQ_DECODER_HIDDEN};
  static uint32_t head_weight_dims[] = {1, 1, 1, TQ_DECODER_HEAD_DIM};
  static uint32_t frequency_dims[] = {1, 1, 1, TQ_DECODER_HEAD_DIM / 2};
  static uint32_t scalar_dims[] = {1, 1, 1, 1};

  // 0: hidden RMSNorm -> FP16 linear input.
  VALIDATE(models[0].addTensor(
               "hidden", tensor("hidden", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_32, hidden_dims, 4)),
           error);
  VALIDATE(models[0].addTensor(
               "weight", tensor("weight", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_32, hidden_weight_dims, 4)),
           error);
  VALIDATE(models[0].addTensor(
               "epsilon", tensor("epsilon", QNN_TENSOR_TYPE_APP_WRITE,
                                   QNN_DATATYPE_FLOAT_32, scalar_dims, 4)),
           error);
  const char* rms_inputs[] = {"hidden", "weight", "epsilon"};
  Qnn_Tensor_t rms_outputs[] = {
      tensor("normalized", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_16,
             hidden_dims, 4)};
  VALIDATE(models[0].addNode(QNN_OPCONFIG_VERSION_1, "rmsnorm_node",
                             "examples.OpPackage", "TqDecoderRmsNorm",
                             nullptr, 0, rms_inputs, 3, rms_outputs, 1),
           error);

  auto add_rope_graph = [&](QnnModel* model, const char* node_name,
                            uint32_t* data_dims) -> ModelError_t {
    VALIDATE(model->addTensor(
                 "projection",
                 tensor("projection", QNN_TENSOR_TYPE_APP_WRITE,
                        QNN_DATATYPE_FLOAT_16, data_dims, 4)),
             error);
    VALIDATE(model->addTensor(
                 "head_weight",
                 tensor("head_weight", QNN_TENSOR_TYPE_APP_WRITE,
                        QNN_DATATYPE_FLOAT_32, head_weight_dims, 4)),
             error);
    VALIDATE(model->addTensor(
                 "inverse_frequency",
                 tensor("inverse_frequency", QNN_TENSOR_TYPE_APP_WRITE,
                        QNN_DATATYPE_FLOAT_32, frequency_dims, 4)),
             error);
    VALIDATE(model->addTensor(
                 "position",
                 tensor("position", QNN_TENSOR_TYPE_APP_WRITE,
                        QNN_DATATYPE_INT_32, scalar_dims, 4)),
             error);
    VALIDATE(model->addTensor(
                 "epsilon",
                 tensor("epsilon", QNN_TENSOR_TYPE_APP_WRITE,
                        QNN_DATATYPE_FLOAT_32, scalar_dims, 4)),
             error);
    const char* inputs[] = {"projection", "head_weight", "inverse_frequency",
                            "position", "epsilon"};
    Qnn_Tensor_t outputs[] = {
        tensor("rotated", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
               data_dims, 4)};
    VALIDATE(model->addNode(QNN_OPCONFIG_VERSION_1, node_name,
                            "examples.OpPackage", "TqDecoderHeadNormRope",
                            nullptr, 0, inputs, 5, outputs, 1),
             error);
    return MODEL_NO_ERROR;
  };
  VALIDATE(add_rope_graph(&models[1], "q_rope_node", q_dims), error);
  VALIDATE(add_rope_graph(&models[2], "k_rope_node", kv_dims), error);

  // 3: V projection FP16 -> attention FP32.
  VALIDATE(models[3].addTensor(
               "source", tensor("source", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_16, kv_dims, 4)),
           error);
  const char* v_cast_inputs[] = {"source"};
  Qnn_Tensor_t v_cast_outputs[] = {
      tensor("converted", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
             kv_dims, 4)};
  VALIDATE(models[3].addNode(QNN_OPCONFIG_VERSION_1, "v_cast_node",
                             "examples.OpPackage", "TqDecoderCastF16F32",
                             nullptr, 0, v_cast_inputs, 1, v_cast_outputs, 1),
           error);

  // 4: attention context FP32 -> O-projection FP16.
  VALIDATE(models[4].addTensor(
               "source", tensor("source", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_32, q_dims, 4)),
           error);
  const char* context_cast_inputs[] = {"source"};
  Qnn_Tensor_t context_cast_outputs[] = {
      tensor("converted", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_16,
             q_dims, 4)};
  VALIDATE(models[4].addNode(QNN_OPCONFIG_VERSION_1, "context_cast_node",
                             "examples.OpPackage", "TqDecoderCastF32F16",
                             nullptr, 0, context_cast_inputs, 1,
                             context_cast_outputs, 1),
           error);

  // 5: attention residual and post-attention RMSNorm in one execute.
  VALIDATE(models[5].addTensor(
               "hidden", tensor("hidden", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_32, hidden_dims, 4)),
           error);
  VALIDATE(models[5].addTensor(
               "branch", tensor("branch", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_16, hidden_dims, 4)),
           error);
  VALIDATE(models[5].addTensor(
               "weight", tensor("weight", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_32, hidden_weight_dims, 4)),
           error);
  VALIDATE(models[5].addTensor(
               "epsilon", tensor("epsilon", QNN_TENSOR_TYPE_APP_WRITE,
                                   QNN_DATATYPE_FLOAT_32, scalar_dims, 4)),
           error);
  const char* residual_rms_inputs[] = {"hidden", "branch", "weight",
                                       "epsilon"};
  Qnn_Tensor_t residual_rms_outputs[] = {
      tensor("residual", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
             hidden_dims, 4),
      tensor("normalized", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_16,
             hidden_dims, 4)};
  VALIDATE(models[5].addNode(
               QNN_OPCONFIG_VERSION_1, "residual_rmsnorm_node",
               "examples.OpPackage", "TqDecoderResidualRmsNorm", nullptr, 0,
               residual_rms_inputs, 4, residual_rms_outputs, 2),
           error);

  // 6: SiLU(gate) * up.
  VALIDATE(models[6].addTensor(
               "gate", tensor("gate", QNN_TENSOR_TYPE_APP_WRITE,
                                QNN_DATATYPE_FLOAT_16, intermediate_dims, 4)),
           error);
  VALIDATE(models[6].addTensor(
               "up", tensor("up", QNN_TENSOR_TYPE_APP_WRITE,
                              QNN_DATATYPE_FLOAT_16, intermediate_dims, 4)),
           error);
  const char* silu_inputs[] = {"gate", "up"};
  Qnn_Tensor_t silu_outputs[] = {
      tensor("gated", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_16,
             intermediate_dims, 4)};
  VALIDATE(models[6].addNode(QNN_OPCONFIG_VERSION_1, "silu_multiply_node",
                             "examples.OpPackage", "TqDecoderSiluMultiply",
                             nullptr, 0, silu_inputs, 2, silu_outputs, 1),
           error);

  // 7: MLP residual, restoring hidden_a for the next layer.
  VALIDATE(models[7].addTensor(
               "hidden", tensor("hidden", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_32, hidden_dims, 4)),
           error);
  VALIDATE(models[7].addTensor(
               "branch", tensor("branch", QNN_TENSOR_TYPE_APP_WRITE,
                                  QNN_DATATYPE_FLOAT_16, hidden_dims, 4)),
           error);
  const char* residual_inputs[] = {"hidden", "branch"};
  Qnn_Tensor_t residual_outputs[] = {
      tensor("residual", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32,
             hidden_dims, 4)};
  VALIDATE(models[7].addNode(QNN_OPCONFIG_VERSION_1, "residual_node",
                             "examples.OpPackage", "TqDecoderResidual",
                             nullptr, 0, residual_inputs, 2,
                             residual_outputs, 1),
           error);

  VALIDATE(getGraphInfoFromModels(models, kGraphCount, graph_info), error);
  *graph_count = kGraphCount;
  return error;
}

QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs,
                                              uint32_t count) {
  return qnn_wrapper_api::freeGraphsInfo(graphs, count);
}
}  // extern "C"
