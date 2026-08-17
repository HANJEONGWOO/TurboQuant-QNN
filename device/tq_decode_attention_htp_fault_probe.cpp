// Phase-4 attention post-graphExecute failure/retry hardware probe.
//
// This executable must be linked against tq_decode_attention_htp.cpp compiled
// with TQ_DECODE_ATTENTION_FAULT_INJECTION.  It arms the second successful HTP
// graphExecute, proves that the adapter returns non-OK before publishing the
// application context/metrics, and retries on the same live session.  The KV
// allocation is read-only throughout, and the retry is compared with the real
// production CPU attention reference.
#include "turboquant_custom_op_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern "C" void* tq_test_make_fp16_rpcmem_cache(
    uint32_t, uint32_t, uint32_t, uint32_t, const char*,
    TqKvBufferDescriptor*);
extern "C" void* tq_test_make_tq4_rpcmem_cache(
    uint32_t, uint32_t, uint32_t, uint32_t, const char*,
    TqKvBufferDescriptor*);
extern "C" void tq_test_fp16_set_committed(
    const TqKvBufferDescriptor*, uint32_t, uint32_t);
extern "C" void tq_test_fp16_free(void*);
extern "C" void tq_test_tq4_free(void*);

namespace {

constexpr uint32_t kLayers = 2;
constexpr uint32_t kQueryHeads = 4;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kMaxTokens = 64;
constexpr uint32_t kWarmLayer = 0;
constexpr uint32_t kWarmPosition = 7;
constexpr uint32_t kFaultLayer = 1;
constexpr uint32_t kFaultPosition = 31;
constexpr uint64_t kContextElements =
    static_cast<uint64_t>(kQueryHeads) * kHeadDim;

struct LayerTransforms {
  std::vector<float> k_signs_in;
  std::vector<float> k_signs_out;
  std::vector<float> k_codebook;
  std::vector<float> v_signs_in;
  std::vector<float> v_signs_out;
  std::vector<float> v_codebook;
};

struct AdapterCounters {
  uint64_t calls = 0;
  uint64_t executes = 0;
  uint64_t input_copies = 0;
  uint64_t input_copy_bytes = 0;
  uint64_t output_copies = 0;
  uint64_t output_copy_bytes = 0;
  uint64_t kv_staging = 0;
  uint64_t persistent_registrations = 0;
  uint64_t plane_reregistrations = 0;
  uint64_t rejected = 0;
  uint64_t sessions = 0;
};

struct ApplicationFlow {
  uint64_t downstream_calls = 0;
  uint64_t commit_points_reached = 0;
  uint64_t cpu_fallback_calls = 0;
};

AdapterCounters snapshot_counters() {
  AdapterCounters result;
  tq_decode_attention_htp_counters(
      &result.calls, &result.executes, &result.input_copies,
      &result.input_copy_bytes, &result.output_copies,
      &result.output_copy_bytes, &result.kv_staging,
      &result.persistent_registrations, &result.plane_reregistrations,
      &result.rejected);
  tq_decode_attention_htp_sessions(&result.sessions);
  return result;
}

uint32_t dispatch_fail_closed(const TqDecodeAttentionInvocation* invocation,
                              ApplicationFlow* flow) {
  const uint32_t status = tq_decode_attention_htp(invocation);
  if (status != TQ_STATUS_OK) return status;
  // This models the production runner's status gate.  A non-OK return reaches
  // neither the downstream projection nor the application metadata commit.
  ++flow->downstream_calls;
  ++flow->commit_points_reached;
  return status;
}

LayerTransforms make_transforms(uint32_t layer) {
  LayerTransforms result;
  result.k_signs_in.resize(kHeadDim);
  result.k_signs_out.resize(kHeadDim);
  result.v_signs_in.resize(kHeadDim);
  result.v_signs_out.resize(kHeadDim);
  result.k_codebook.resize(16);
  result.v_codebook.resize(16);
  for (uint32_t channel = 0; channel < kHeadDim; ++channel) {
    result.k_signs_in[channel] =
        ((channel + layer) % 3u) == 0u ? -1.0f : 1.0f;
    result.k_signs_out[channel] =
        ((channel + layer * 2u) % 5u) == 0u ? -1.0f : 1.0f;
    result.v_signs_in[channel] =
        ((channel + layer * 3u) % 7u) == 0u ? -1.0f : 1.0f;
    result.v_signs_out[channel] =
        ((channel + layer * 5u) % 11u) == 0u ? -1.0f : 1.0f;
  }
  const float k_step = 0.03125f + static_cast<float>(layer) * 0.00390625f;
  const float v_step = 0.02734375f + static_cast<float>(layer) * 0.001953125f;
  for (uint32_t index = 0; index < 16; ++index) {
    result.k_codebook[index] =
        (static_cast<float>(index) - 7.5f) * k_step;
    result.v_codebook[index] =
        (static_cast<float>(index) - 7.5f) * v_step;
  }
  return result;
}

TqTransformDescriptor transform_view(const std::vector<float>& signs_in,
                                     const std::vector<float>& signs_out,
                                     const std::vector<float>& codebook) {
  return {signs_in.data(), signs_out.data(), kHeadDim, codebook.data(),
          static_cast<uint32_t>(codebook.size())};
}

void fill_query(std::vector<float>* query, uint32_t seed) {
  for (uint32_t head = 0; head < kQueryHeads; ++head) {
    for (uint32_t channel = 0; channel < kHeadDim; ++channel) {
      (*query)[static_cast<size_t>(head) * kHeadDim + channel] =
          std::sin(static_cast<float>((head + 1u) * (channel + 3u) + seed) *
                   0.013f);
    }
  }
}

bool populate_cache(const TqKvBufferDescriptor& buffer,
                    const std::vector<LayerTransforms>& transforms,
                    std::string* error) {
  const uint64_t elements =
      static_cast<uint64_t>(kMaxTokens) * kKvHeads * kHeadDim;
  std::vector<float> key(static_cast<size_t>(elements));
  std::vector<float> value(static_cast<size_t>(elements));
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    for (uint64_t index = 0; index < elements; ++index) {
      key[static_cast<size_t>(index)] = std::sin(
          static_cast<float>(index + static_cast<uint64_t>(layer) * 101u + 1u) *
          0.007f);
      value[static_cast<size_t>(index)] = std::cos(
          static_cast<float>(index + static_cast<uint64_t>(layer) * 73u + 5u) *
          0.009f);
    }
    TqKvAppendMetrics metrics{};
    std::array<char, 256> message{};
    TqKvAppendInvocation invocation{};
    invocation.kv_buffer = &buffer;
    invocation.k_new = {key.data(), elements};
    invocation.v_new = {value.data(), elements};
    invocation.k_transform = transform_view(
        transforms[layer].k_signs_in, transforms[layer].k_signs_out,
        transforms[layer].k_codebook);
    invocation.v_transform = transform_view(
        transforms[layer].v_signs_in, transforms[layer].v_signs_out,
        transforms[layer].v_codebook);
    invocation.layer = layer;
    invocation.position = 0;
    invocation.rows = kMaxTokens;
    invocation.kv_heads = kKvHeads;
    invocation.head_dim = kHeadDim;
    invocation.metrics = &metrics;
    invocation.error_message = message.data();
    invocation.error_message_bytes = message.size();
    if (tq_kv_append_cpu(&invocation) != TQ_STATUS_OK) {
      *error = message.data();
      return false;
    }
  }
  return true;
}

TqDecodeAttentionInvocation make_attention_invocation(
    const TqKvBufferDescriptor* buffer, const LayerTransforms& transform,
    uint32_t layer, uint32_t position, const std::vector<float>& query,
    std::vector<float>* context, TqDecodeAttentionMetrics* metrics,
    std::array<char, 256>* error) {
  TqDecodeAttentionInvocation result{};
  result.kv_buffer = buffer;
  result.query = {query.data(), static_cast<uint64_t>(query.size())};
  result.context = {context->data(), static_cast<uint64_t>(context->size())};
  result.k_transform = transform_view(
      transform.k_signs_in, transform.k_signs_out, transform.k_codebook);
  result.v_transform = transform_view(
      transform.v_signs_in, transform.v_signs_out, transform.v_codebook);
  result.attention_mask =
      {TQ_ATTENTION_MASK_CAUSAL, position, 1, position + 1u};
  result.layer = layer;
  result.query_heads = kQueryHeads;
  result.kv_heads = kKvHeads;
  result.head_dim = kHeadDim;
  result.metrics = metrics;
  result.error_message = error->data();
  result.error_message_bytes = error->size();
  return result;
}

struct Difference {
  double relative_rms = 0.0;
  double cosine = 0.0;
  float maximum_absolute = 0.0f;
};

Difference compare(const std::vector<float>& reference,
                   const std::vector<float>& actual) {
  double squared_error = 0.0;
  double squared_reference = 0.0;
  double squared_actual = 0.0;
  double dot = 0.0;
  float maximum_absolute = 0.0f;
  for (size_t index = 0; index < reference.size(); ++index) {
    const double difference =
        static_cast<double>(actual[index]) - reference[index];
    squared_error += difference * difference;
    squared_reference +=
        static_cast<double>(reference[index]) * reference[index];
    squared_actual += static_cast<double>(actual[index]) * actual[index];
    dot += static_cast<double>(actual[index]) * reference[index];
    maximum_absolute = std::max(
        maximum_absolute, std::abs(actual[index] - reference[index]));
  }
  Difference result;
  result.relative_rms =
      std::sqrt(squared_error / std::max(squared_reference, 1.0e-30));
  result.cosine = dot / std::sqrt(
                            std::max(squared_actual * squared_reference,
                                     1.0e-30));
  result.maximum_absolute = maximum_absolute;
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  std::string backend = "libQnnHtp.so";
  std::string arm_package = "libOpPkgExample_arm.so";
  std::string v81_package = "libOpPkgExample_v81skel.so";
  std::string model;
  bool tq4 = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (index + 1 >= argc) {
      std::fprintf(stderr, "FAULT_RETRY_FATAL: missing value for %s\n",
                   argument.c_str());
      return 2;
    }
    const std::string value = argv[++index];
    if (argument == "--backend") backend = value;
    else if (argument == "--arm-package") arm_package = value;
    else if (argument == "--v81-package") v81_package = value;
    else if (argument == "--model") model = value;
    else if (argument == "--encoding") tq4 = value == "tq4";
    else {
      std::fprintf(stderr, "FAULT_RETRY_FATAL: unknown option %s\n",
                   argument.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: --model is required\n");
    return 2;
  }

  const char* const abi =
      "000102030405060708090a0b0c0d0e0f"
      "101112131415161718191a1b1c1d1e1f";
  TqKvBufferDescriptor buffer{};
  void* const cache = tq4 ? tq_test_make_tq4_rpcmem_cache(
                                kLayers, kKvHeads, kHeadDim, kMaxTokens, abi,
                                &buffer)
                          : tq_test_make_fp16_rpcmem_cache(
                                kLayers, kKvHeads, kHeadDim, kMaxTokens, abi,
                                &buffer);
  if (cache == nullptr) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: rpcmem cache allocation failed\n");
    return 2;
  }
  std::vector<LayerTransforms> transforms;
  transforms.reserve(kLayers);
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    transforms.push_back(make_transforms(layer));
  }
  std::string population_error;
  if (!populate_cache(buffer, transforms, &population_error)) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: cache population failed: %s\n",
                 population_error.c_str());
    if (tq4) tq_test_tq4_free(cache);
    else tq_test_fp16_free(cache);
    return 2;
  }
  tq_test_fp16_set_committed(&buffer, kWarmLayer, kWarmPosition);
  tq_test_fp16_set_committed(&buffer, kFaultLayer, kFaultPosition);

  std::array<char, 512> lifecycle_error{};
  const char* const fp16_model = tq4 ? "" : model.c_str();
  const char* const tq4_model = tq4 ? model.c_str() : "";
  uint32_t status = tq_decode_attention_htp_configure(
      backend.c_str(), arm_package.c_str(), v81_package.c_str(), fp16_model,
      "", tq4_model, "", lifecycle_error.data(), lifecycle_error.size());
  if (status != TQ_STATUS_OK) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: configure failed: %s\n",
                 lifecycle_error.data());
    if (tq4) tq_test_tq4_free(cache);
    else tq_test_fp16_free(cache);
    return 2;
  }
  const uint32_t row_shape = 1;
  status = tq_decode_attention_htp_prepare(
      &buffer, kQueryHeads, &row_shape, 1, lifecycle_error.data(),
      lifecycle_error.size());
  if (status != TQ_STATUS_OK) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: prepare failed: %s\n",
                 lifecycle_error.data());
    tq_decode_attention_htp_shutdown();
    if (tq4) tq_test_tq4_free(cache);
    else tq_test_fp16_free(cache);
    return 2;
  }

  std::vector<float> warm_query(static_cast<size_t>(kContextElements));
  std::vector<float> fault_query(static_cast<size_t>(kContextElements));
  fill_query(&warm_query, 11);
  fill_query(&fault_query, 37);

  std::vector<float> reference(static_cast<size_t>(kContextElements), 0.0f);
  TqDecodeAttentionMetrics reference_metrics{};
  std::array<char, 256> reference_error{};
  TqDecodeAttentionInvocation reference_invocation = make_attention_invocation(
      &buffer, transforms[kFaultLayer], kFaultLayer, kFaultPosition,
      fault_query, &reference, &reference_metrics, &reference_error);
  if (tq_decode_attention_cpu(&reference_invocation) != TQ_STATUS_OK) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: CPU reference failed: %s\n",
                 reference_error.data());
    tq_decode_attention_htp_shutdown();
    if (tq4) tq_test_tq4_free(cache);
    else tq_test_fp16_free(cache);
    return 2;
  }

  std::vector<uint8_t> allocation_before(
      static_cast<size_t>(buffer.allocation_bytes));
  std::memcpy(allocation_before.data(), buffer.allocation_base,
              allocation_before.size());

  tq_decode_attention_htp_reset_counters();
  const AdapterCounters after_reset = snapshot_counters();
  if (setenv("TQ_DECODE_ATTENTION_HTP_FAIL_AFTER_EXECUTES", "2", 1) != 0) {
    std::fprintf(stderr, "FAULT_RETRY_FATAL: setenv failed\n");
    tq_decode_attention_htp_shutdown();
    if (tq4) tq_test_tq4_free(cache);
    else tq_test_fp16_free(cache);
    return 2;
  }
  ApplicationFlow flow{};
  std::vector<float> warm_context(static_cast<size_t>(kContextElements), 0.0f);
  TqDecodeAttentionMetrics warm_metrics{};
  std::array<char, 256> warm_error{};
  TqDecodeAttentionInvocation warm_invocation = make_attention_invocation(
      &buffer, transforms[kWarmLayer], kWarmLayer, kWarmPosition, warm_query,
      &warm_context, &warm_metrics, &warm_error);
  const uint32_t warm_status = dispatch_fail_closed(&warm_invocation, &flow);
  const AdapterCounters after_warm = snapshot_counters();

  std::vector<float> failed_context(static_cast<size_t>(kContextElements),
                                    -777.25f);
  const std::vector<float> failed_context_before = failed_context;
  TqDecodeAttentionMetrics failed_metrics{};
  std::memset(&failed_metrics, 0xA5, sizeof(failed_metrics));
  const TqDecodeAttentionMetrics failed_metrics_before = failed_metrics;
  std::array<char, 256> failed_error{};
  TqDecodeAttentionInvocation failed_invocation = make_attention_invocation(
      &buffer, transforms[kFaultLayer], kFaultLayer, kFaultPosition,
      fault_query, &failed_context, &failed_metrics, &failed_error);
  const ApplicationFlow flow_before_failure = flow;
  const uint32_t failed_status =
      dispatch_fail_closed(&failed_invocation, &flow);
  const std::string failed_message(failed_error.data());
  const AdapterCounters after_failure = snapshot_counters();
  const bool context_unchanged =
      std::memcmp(failed_context.data(), failed_context_before.data(),
                  failed_context.size() * sizeof(float)) == 0;
  const bool metrics_unchanged =
      std::memcmp(&failed_metrics, &failed_metrics_before,
                  sizeof(failed_metrics)) == 0;
  const bool allocation_unchanged_after_failure =
      std::memcmp(allocation_before.data(), buffer.allocation_base,
                  allocation_before.size()) == 0;
  const bool flow_unchanged =
      flow.downstream_calls == flow_before_failure.downstream_calls &&
      flow.commit_points_reached ==
          flow_before_failure.commit_points_reached &&
      flow.cpu_fallback_calls == flow_before_failure.cpu_fallback_calls;
  const uint64_t failed_downstream_delta =
      flow.downstream_calls - flow_before_failure.downstream_calls;
  const uint64_t failed_commit_delta =
      flow.commit_points_reached - flow_before_failure.commit_points_reached;
  const uint64_t failed_fallback_delta =
      flow.cpu_fallback_calls - flow_before_failure.cpu_fallback_calls;

  unsetenv("TQ_DECODE_ATTENTION_HTP_FAIL_AFTER_EXECUTES");
  std::fill(failed_context.begin(), failed_context.end(), -333.5f);
  failed_metrics = TqDecodeAttentionMetrics{};
  failed_error.fill('\0');
  const uint32_t retry_status =
      dispatch_fail_closed(&failed_invocation, &flow);
  const AdapterCounters after_retry = snapshot_counters();
  const bool allocation_unchanged_after_retry =
      std::memcmp(allocation_before.data(), buffer.allocation_base,
                  allocation_before.size()) == 0;
  const Difference difference = compare(reference, failed_context);

  const bool counter_contract =
      after_warm.calls == 1 && after_warm.executes == 1 &&
      after_warm.output_copies == 1 && after_warm.rejected == 0 &&
      after_failure.calls == 1 && after_failure.executes == 2 &&
      after_failure.output_copies == 1 && after_failure.rejected == 1 &&
      after_retry.calls == 2 && after_retry.executes == 3 &&
      after_retry.output_copies == 2 && after_retry.rejected == 1 &&
      after_retry.kv_staging == 0 &&
      after_retry.plane_reregistrations == 0;
  const bool lifetime_counter_contract =
      after_reset.sessions == 0 && after_reset.persistent_registrations == 0 &&
      after_warm.sessions == after_reset.sessions &&
      after_warm.persistent_registrations ==
          after_reset.persistent_registrations &&
      after_failure.sessions == after_warm.sessions &&
      after_failure.persistent_registrations ==
          after_warm.persistent_registrations &&
      after_retry.sessions == after_failure.sessions &&
      after_retry.persistent_registrations ==
          after_failure.persistent_registrations;
  const bool numerical_parity =
      difference.relative_rms <= 2.0e-4 && difference.cosine >= 0.999999;
  const bool error_marker =
      failed_message.find("TQ_DECODE_ATTENTION_FAULT_HOOK_ACTIVE") !=
      std::string::npos;
  const bool pass =
      warm_status == TQ_STATUS_OK && failed_status != TQ_STATUS_OK &&
      retry_status == TQ_STATUS_OK && context_unchanged && metrics_unchanged &&
      allocation_unchanged_after_failure && allocation_unchanged_after_retry &&
      flow_unchanged && flow.cpu_fallback_calls == 0 && counter_contract &&
      lifetime_counter_contract && error_marker && numerical_parity;

  std::printf(
      "ATTENTION_MID_EXECUTE encoding=%s fail_after=2 warm_rc=%u "
      "failed_rc=%u executes_before_failure=%llu app_context_unchanged=%d "
      "metrics_unchanged=%d kv_allocation_unchanged=%d "
      "downstream_delta=%llu commit_delta=%llu cpu_fallback_delta=%llu "
      "warm_session_delta=%llu failure_session_delta=%llu "
      "warm_persistent_registration_delta=%llu "
      "failure_persistent_registration_delta=%llu\n",
      tq4 ? "tq4" : "fp16", warm_status, failed_status,
      static_cast<unsigned long long>(after_failure.executes),
      context_unchanged ? 1 : 0, metrics_unchanged ? 1 : 0,
      allocation_unchanged_after_failure ? 1 : 0,
      static_cast<unsigned long long>(failed_downstream_delta),
      static_cast<unsigned long long>(failed_commit_delta),
      static_cast<unsigned long long>(failed_fallback_delta),
      static_cast<unsigned long long>(after_warm.sessions -
                                      after_reset.sessions),
      static_cast<unsigned long long>(after_failure.sessions -
                                      after_warm.sessions),
      static_cast<unsigned long long>(
          after_warm.persistent_registrations -
          after_reset.persistent_registrations),
      static_cast<unsigned long long>(
          after_failure.persistent_registrations -
          after_warm.persistent_registrations));
  std::printf(
      "ATTENTION_RETRY encoding=%s retry_rc=%u rel_rms=%.9g cosine=%.9g "
      "max_abs=%.9g kv_allocation_unchanged=%d calls=%llu executes=%llu "
      "output_copies=%llu rejected=%llu retry_session_delta=%llu "
      "retry_persistent_registration_delta=%llu\n",
      tq4 ? "tq4" : "fp16", retry_status, difference.relative_rms,
      difference.cosine, difference.maximum_absolute,
      allocation_unchanged_after_retry ? 1 : 0,
      static_cast<unsigned long long>(after_retry.calls),
      static_cast<unsigned long long>(after_retry.executes),
      static_cast<unsigned long long>(after_retry.output_copies),
      static_cast<unsigned long long>(after_retry.rejected),
      static_cast<unsigned long long>(after_retry.sessions -
                                      after_failure.sessions),
      static_cast<unsigned long long>(
          after_retry.persistent_registrations -
          after_failure.persistent_registrations));
  std::printf(
      "ATTENTION_FAULT_RETRY_SUMMARY encoding=%s hook_active=1 "
      "error_marker=%d post_execute_fail_closed=%d same_session_retry=%d "
      "cpu_reference_match=%d cpu_fallback_calls=%llu kv_output_staging=%llu "
      "plane_reregistrations=%llu session_recreations=%llu "
      "persistent_registration_delta=%llu same_prepared_graph_reused=%d "
      "pass=%d\n",
      tq4 ? "tq4" : "fp16",
      error_marker ? 1 : 0,
      (failed_status != TQ_STATUS_OK && context_unchanged &&
       metrics_unchanged && allocation_unchanged_after_failure &&
       flow_unchanged)
          ? 1
          : 0,
      retry_status == TQ_STATUS_OK ? 1 : 0, numerical_parity ? 1 : 0,
      static_cast<unsigned long long>(flow.cpu_fallback_calls),
      static_cast<unsigned long long>(after_retry.kv_staging),
      static_cast<unsigned long long>(after_retry.plane_reregistrations),
      static_cast<unsigned long long>(after_retry.sessions -
                                      after_reset.sessions),
      static_cast<unsigned long long>(
          after_retry.persistent_registrations -
          after_reset.persistent_registrations),
      lifetime_counter_contract ? 1 : 0,
      pass ? 1 : 0);

  tq_decode_attention_htp_shutdown();
  if (tq4) tq_test_tq4_free(cache);
  else tq_test_fp16_free(cache);
  return pass ? 0 : 1;
}
