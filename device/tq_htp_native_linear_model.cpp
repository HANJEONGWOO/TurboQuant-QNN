// Offline-only FP16 FullyConnected graph composer, shared by M=1 and prefill.
// The generated translation unit prepends TQ_LINEAR_SPECS and TQ_LINEAR_ROWS.
#include "QnnModel.hpp"
#include "QnnOpDef.h"
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
using namespace qnn_wrapper_api;
namespace {
struct Spec { const char* name; uint32_t in; uint32_t out; };
constexpr Spec specs[] = { TQ_LINEAR_SPECS };
std::vector<std::vector<char>> weights;
Qnn_Tensor_t tensor(const char* name, Qnn_TensorType_t type, uint32_t* dims) {
  Qnn_Tensor_t value = QNN_TENSOR_INIT;
  value.version = QNN_TENSOR_VERSION_1;
  value.v1.name = name; value.v1.type = type;
  value.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
  value.v1.dataType = QNN_DATATYPE_FLOAT_16;
  value.v1.rank = 2; value.v1.dimensions = dims;
  value.v1.memType = type == QNN_TENSOR_TYPE_STATIC ? QNN_TENSORMEMTYPE_RAW : QNN_TENSORMEMTYPE_MEMHANDLE;
  return value;
}
}
extern "C" {
QNN_API ModelError_t QnnModel_composeGraphs(
    Qnn_BackendHandle_t backend, QNN_INTERFACE_VER_TYPE interface,
    Qnn_ContextHandle_t context, const GraphConfigInfo_t** config_info,
    const uint32_t config_count, GraphInfoPtr_t** graphs, uint32_t* graph_count,
    bool, QnnLog_Callback_t, QnnLog_Level_t) {
  constexpr uint32_t count = sizeof(specs) / sizeof(specs[0]);
  QnnModel models[count];
  weights.resize(count);
  ModelError_t error = MODEL_NO_ERROR;
  const char* directory = std::getenv("TQ_LINEAR_STATIC_DIR");
  if (directory == nullptr) return MODEL_TENSOR_ERROR;
  for (uint32_t i = 0; i < count; ++i) {
    const auto& spec = specs[i];
    auto& model = models[i];
    const QnnGraph_Config_t** configs = nullptr;
    VALIDATE(getQnnGraphConfigFromInfo(spec.name, config_info, config_count, configs), error);
    VALIDATE(model.initialize(backend, interface, context, spec.name, false, true, configs), error);
    uint32_t in[] = {TQ_LINEAR_ROWS, spec.in}, out[] = {TQ_LINEAR_ROWS, spec.out};
    uint32_t shape[] = {spec.out, spec.in};
    const uint64_t bytes = static_cast<uint64_t>(spec.out) * spec.in * 2;
    if (bytes > UINT32_MAX) return MODEL_TENSOR_ERROR;
    weights[i].resize(bytes);
    std::ifstream file(std::string(directory) + "/" + spec.name + ".raw", std::ios::binary);
    if (!file.read(weights[i].data(), bytes) || file.peek() != EOF) return MODEL_TENSOR_ERROR;
    auto weight = tensor("W", QNN_TENSOR_TYPE_STATIC, shape);
    weight.v1.clientBuf = {weights[i].data(), static_cast<uint32_t>(bytes)};
    VALIDATE(model.addTensor("W", weight), error);
    VALIDATE(model.addTensor("x", tensor("x", QNN_TENSOR_TYPE_APP_WRITE, in)), error);
    const char* inputs[] = {"x", "W"};
    Qnn_Tensor_t outputs[] = {tensor("y", QNN_TENSOR_TYPE_APP_READ, out)};
    VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, "fc", "qti.aisw", "FullyConnected",
                          nullptr, 0, inputs, 2, outputs, 1), error);
  }
  *graph_count = count;
  // The context generator owns/frees GraphInfo entries individually. The SDK
  // helper's multi-model form instead returns pointers into one allocation,
  // whose second entry is not a valid free() target. Obtain independently owned
  // entries with its single-model form; retain the same graph/tensor contents.
  *graphs = static_cast<GraphInfoPtr_t*>(std::calloc(count, sizeof(GraphInfoPtr_t)));
  if (*graphs == nullptr) return MODEL_GRAPH_ERROR;
  for (uint32_t i = 0; i < count; ++i) {
    GraphInfoPtr_t* single = nullptr;
    error = getGraphInfoFromModels(&models[i], 1, &single);
    if (error != MODEL_NO_ERROR) return error;
    (*graphs)[i] = single[0];
    std::free(single);
  }
  return MODEL_NO_ERROR;
}
QNN_API ModelError_t QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphs, uint32_t count) {
  if (graphs == nullptr || *graphs == nullptr) return MODEL_TENSOR_ERROR;
  for (uint32_t i = 0; i < count; ++i) {
    auto* graph = (*graphs)[i];
    if (graph == nullptr) continue;
    std::free(graph->graphName);
    freeQnnTensors(graph->inputTensors, graph->numInputTensors);
    freeQnnTensors(graph->outputTensors, graph->numOutputTensors);
    std::free(graph);
  }
  std::free(*graphs);
  *graphs = nullptr;
  return MODEL_NO_ERROR;
}
}
