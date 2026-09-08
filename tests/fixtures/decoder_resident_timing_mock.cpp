// Host-only instrumentation test. QNN execution is mocked; no HTP numerical
// correctness or device performance claim is made by this test.
#include "tq_decoder_resident_htp.cpp"

#include <cassert>
#include <iostream>
#include <thread>

extern "C" uint32_t tq_kv_append_htp_release_runtime(
    void*, char*, uint64_t) {
  return TQ_STATUS_OK;
}

namespace {
bool fail_execute = false;
uint64_t mock_calls = 0;

Qnn_ErrorHandle_t execute_mock(
    Qnn_GraphHandle_t, const Qnn_Tensor_t* inputs, uint32_t input_count,
    Qnn_Tensor_t* outputs, uint32_t output_count,
    Qnn_ProfileHandle_t profile, Qnn_SignalHandle_t signal) {
  assert(input_count == 1 && output_count == 1);
  assert(inputs != nullptr && outputs != nullptr);
  assert(profile == nullptr && signal == nullptr);
  ++mock_calls;
  // Make the wall-time measurement deterministic enough to detect omissions;
  // this is deliberately not a simulated DSP/HTP kernel duration.
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  return fail_execute ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
}
}  // namespace

int main() {
  static_assert(sizeof(TqDecoderResidentCounters) == 10 * sizeof(uint64_t),
                "timing must not change the existing counter ABI");
  g_config.qnn.graphExecute = execute_mock;
  Qnn_Tensor_t input = QNN_TENSOR_INIT;
  Qnn_Tensor_t output = QNN_TENSOR_INIT;
  GraphInfo info{};
  info.inputTensors = &input;
  info.numInputTensors = 1;
  info.outputTensors = &output;
  info.numOutputTensors = 1;
  RowSession row;
  row.graphs.emplace("mock", Graph{&info});
  const auto memhandle = reinterpret_cast<Qnn_MemHandle_t>(uintptr_t{1});
  std::string error;
  uint64_t measured = UINT64_MAX;
  tq_decoder_resident_htp_timings(nullptr);
  tq_decoder_resident_htp_reset_counters();
  tq_decoder_resident_htp_timings(&measured);
  assert(measured == 0);

  assert(execute(&row, "mock", {memhandle}, {memhandle}, &error) == TQ_STATUS_OK);
  tq_decoder_resident_htp_timings(&measured);
  assert(measured > 0 && g_counters.value.graph_executes == 1 && mock_calls == 1);
  const uint64_t first = measured;
  assert(execute(&row, "mock", {memhandle}, {memhandle}, &error) == TQ_STATUS_OK);
  tq_decoder_resident_htp_timings(&measured);
  assert(measured > first && g_counters.value.graph_executes == 2 && mock_calls == 2);

  // Invalid invocations add neither time nor a graph call.
  const uint64_t second = measured;
  assert(execute(&row, "mock", {nullptr}, {memhandle}, &error) ==
         TQ_STATUS_INVALID_ARGUMENT);
  tq_decoder_resident_htp_timings(&measured);
  assert(measured == second && g_counters.value.graph_executes == 2 && mock_calls == 2);

  // Preserve the old successful-execute counter semantics on graph failure,
  // while retaining wall time spent inside the failed QNN call.
  fail_execute = true;
  assert(execute(&row, "mock", {memhandle}, {memhandle}, &error) ==
         TQ_STATUS_EXECUTION_ERROR);
  tq_decoder_resident_htp_timings(&measured);
  assert(measured > second && g_counters.value.graph_executes == 2 && mock_calls == 3);
  g_counters.value.sessions_created = 3;
  g_counters.value.workspaces_created = 4;
  g_counters.value.persistent_mem_registrations = 5;
  tq_decoder_resident_htp_reset_counters();
  tq_decoder_resident_htp_timings(&measured);
  assert(measured == 0 && g_counters.value.graph_executes == 0);
  assert(g_counters.value.sessions_created == 3);
  assert(g_counters.value.workspaces_created == 4);
  assert(g_counters.value.persistent_mem_registrations == 5);
  std::cout << "DECODER_RESIDENT_TIMING_MOCK PASS\n";
}
