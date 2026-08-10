#include "turboquant_custom_op_api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

extern "C" void* tq_test_make_fp16_cache(
    const char*, uint32_t, uint32_t, uint32_t, uint32_t, const char*,
    TqKvBufferDescriptor*);
extern "C" void* tq_test_make_tq4_cache(
    const char*, uint32_t, uint32_t, uint32_t, uint32_t, const char*,
    TqKvBufferDescriptor*);
extern "C" void tq_test_fp16_set_committed(
    const TqKvBufferDescriptor*, uint32_t, uint32_t);
extern "C" void tq_test_fp16_free(void*);
extern "C" void tq_test_tq4_free(void*);

namespace {
constexpr uint32_t kLayers = 2;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kQueryHeads = 4;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kCapacity = 32;
constexpr uint32_t kPast = 8;

bool run_case(bool tq4, const std::string& path) {
  TqKvBufferDescriptor buffer{};
  const char* abi =
      "000102030405060708090a0b0c0d0e0f"
      "101112131415161718191a1b1c1d1e1f";
  void* cache = tq4 ? tq_test_make_tq4_cache(
                          path.c_str(), kLayers, kKvHeads, kHeadDim,
                          kCapacity, abi, &buffer)
                    : tq_test_make_fp16_cache(
                          path.c_str(), kLayers, kKvHeads, kHeadDim,
                          kCapacity, abi, &buffer);
  if (cache == nullptr) return false;

  std::vector<float> signs_in(kHeadDim), signs_out(kHeadDim), codebook(16);
  for (uint32_t channel = 0; channel < kHeadDim; ++channel) {
    signs_in[channel] = channel % 3 == 0 ? -1.0f : 1.0f;
    signs_out[channel] = channel % 5 == 0 ? -1.0f : 1.0f;
  }
  for (uint32_t index = 0; index < 16; ++index) {
    codebook[index] = (static_cast<float>(index) - 7.5f) * 0.03125f;
  }
  const TqTransformDescriptor transform = {
      signs_in.data(), signs_out.data(), kHeadDim, codebook.data(), 16};

  auto append = [&](uint32_t position, uint32_t rows) -> bool {
    const uint64_t elements =
        static_cast<uint64_t>(rows) * kKvHeads * kHeadDim;
    std::vector<float> key(elements), value(elements);
    for (uint64_t index = 0; index < elements; ++index) {
      key[index] = std::sin(static_cast<float>(index + position * 11 + 1) *
                            0.017f);
      value[index] = std::cos(static_cast<float>(index + position * 7 + 3) *
                              0.013f);
    }
    TqKvAppendMetrics metrics{};
    char error[256] = {};
    TqKvAppendInvocation invocation{};
    invocation.kv_buffer = &buffer;
    invocation.k_new = {key.data(), elements};
    invocation.v_new = {value.data(), elements};
    invocation.k_transform = transform;
    invocation.v_transform = transform;
    invocation.layer = 1;
    invocation.position = position;
    invocation.rows = rows;
    invocation.kv_heads = kKvHeads;
    invocation.head_dim = kHeadDim;
    invocation.metrics = &metrics;
    invocation.error_message = error;
    invocation.error_message_bytes = sizeof(error);
    if (tq_kv_append_cpu(&invocation) != TQ_STATUS_OK) {
      std::fprintf(stderr, "append failed: %s\n", error);
      return false;
    }
    return true;
  };

  bool result = append(0, kPast);
  tq_test_fp16_set_committed(&buffer, 1, kPast);
  result = result && append(kPast, 1);

  std::vector<float> query(kQueryHeads * kHeadDim);
  for (size_t index = 0; index < query.size(); ++index) {
    query[index] = std::sin(static_cast<float>(index + 9) * 0.019f);
  }
  std::vector<float> reference(query.size()), online(query.size());
  TqDecodeAttentionMetrics reference_metrics{}, online_metrics{};
  char reference_error[256] = {}, online_error[256] = {};
  TqDecodeAttentionInvocation reference_call{};
  reference_call.kv_buffer = &buffer;
  reference_call.query = {query.data(), query.size()};
  reference_call.context = {reference.data(), reference.size()};
  reference_call.k_transform = transform;
  reference_call.v_transform = transform;
  reference_call.attention_mask = {TQ_ATTENTION_MASK_CAUSAL, kPast, 1,
                                   kPast + 1};
  reference_call.layer = 1;
  reference_call.query_heads = kQueryHeads;
  reference_call.kv_heads = kKvHeads;
  reference_call.head_dim = kHeadDim;
  reference_call.metrics = &reference_metrics;
  reference_call.error_message = reference_error;
  reference_call.error_message_bytes = sizeof(reference_error);
  TqDecodeAttentionInvocation online_call = reference_call;
  online_call.context = {online.data(), online.size()};
  online_call.metrics = &online_metrics;
  online_call.error_message = online_error;
  online_call.error_message_bytes = sizeof(online_error);

  result = result &&
           tq_decode_attention_cpu(&reference_call) == TQ_STATUS_OK &&
           tq_decode_attention_packed_online_cpu(&online_call) == TQ_STATUS_OK;
  double squared_error = 0.0, squared_reference = 0.0;
  for (size_t index = 0; index < reference.size(); ++index) {
    const double difference =
        static_cast<double>(online[index]) - reference[index];
    squared_error += difference * difference;
    squared_reference +=
        static_cast<double>(reference[index]) * reference[index];
  }
  const double relative_rms =
      std::sqrt(squared_error / std::max(squared_reference, 1.0e-30));
  result = result && relative_rms <= 2.0e-5 &&
           reference_metrics.logical_read_bytes ==
               online_metrics.logical_read_bytes &&
           reference_metrics.prior_key_vectors ==
               online_metrics.prior_key_vectors &&
           reference_metrics.prior_value_vectors ==
               online_metrics.prior_value_vectors;

  TqKvLayoutDescriptor layout{};
  layout.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  layout.struct_bytes = sizeof(layout);
  char layout_error[256] = {};
  result = result && tq_kv_layout_describe(
                         &buffer, &layout, layout_error,
                         sizeof(layout_error)) == TQ_STATUS_OK;
  result = result &&
           layout.struct_version == TQ_KV_LAYOUT_DESCRIPTOR_VERSION &&
           layout.struct_bytes == sizeof(layout) &&
           layout.allocation_identity == buffer.allocation_identity &&
           layout.packed_k.offset == buffer.packed_k_offset &&
           layout.packed_v.offset == buffer.packed_v_offset &&
           layout.persistent_plane_count == (tq4 ? 4u : 2u) &&
           layout.hot_window_tokens == 0 &&
           layout.cold_encoding == buffer.encoding &&
           (layout.flags & TQ_KV_LAYOUT_FLAG_PERSISTENT_PLANES) != 0 &&
           (layout.flags & TQ_KV_LAYOUT_FLAG_DIRECT_PACKED_ATTENTION) != 0;

  TqAttentionExecutionDescriptor execution{};
  execution.struct_version = TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION;
  execution.struct_bytes = sizeof(execution);
  result = result && tq_attention_execution_describe(
                         &online_call, 16, &execution) == TQ_STATUS_OK;
  result = result && execution.graph_executes_per_layer == 1 &&
           execution.dispatch_granularity ==
               TQ_ATTENTION_DISPATCH_ONE_LAYER_ALL_HEADS &&
           execution.kv_access == TQ_ATTENTION_KV_ACCESS_DIRECT_PACKED_TILES &&
           execution.softmax_algorithm == TQ_ATTENTION_SOFTMAX_ONLINE &&
           execution.query_heads == kQueryHeads &&
           execution.kv_heads == kKvHeads && execution.kv_tile_tokens == 16 &&
           execution.dense_kv_materialization_bytes == 0;

  TqKvBufferDescriptor invalid_buffer = buffer;
  invalid_buffer.struct_version = 99;
  TqKvLayoutDescriptor rejected_layout{};
  rejected_layout.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  rejected_layout.struct_bytes = sizeof(rejected_layout);
  char rejected_error[128] = {};
  result = result &&
           tq_kv_layout_describe(&invalid_buffer, &rejected_layout,
                                 rejected_error,
                                 sizeof(rejected_error)) != TQ_STATUS_OK &&
           rejected_error[0] != '\0';
  TqAttentionExecutionDescriptor rejected_execution{};
  rejected_execution.struct_version =
      TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION;
  rejected_execution.struct_bytes = sizeof(rejected_execution);
  result = result &&
           tq_attention_execution_describe(&online_call, 0,
                                           &rejected_execution) !=
               TQ_STATUS_OK &&
           online_error[0] != '\0';

  // ABI version/size negotiation: undersized and unsupported requests must
  // fail without touching a byte, while a future-larger v1 caller must keep
  // its unknown tail intact.
  struct LayoutWithFutureTail {
    TqKvLayoutDescriptor descriptor;
    uint8_t tail[32];
  } larger_layout{};
  larger_layout.descriptor.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  larger_layout.descriptor.struct_bytes = sizeof(larger_layout);
  std::fill(std::begin(larger_layout.tail), std::end(larger_layout.tail),
            UINT8_C(0xa5));
  result = result && tq_kv_layout_describe(
                         &buffer, &larger_layout.descriptor, layout_error,
                         sizeof(layout_error)) == TQ_STATUS_OK &&
           std::all_of(std::begin(larger_layout.tail),
                       std::end(larger_layout.tail),
                       [](uint8_t value) { return value == UINT8_C(0xa5); });

  TqKvLayoutDescriptor undersized_layout{};
  undersized_layout.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  undersized_layout.struct_bytes =
      TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES - UINT32_C(1);
  const TqKvLayoutDescriptor undersized_before = undersized_layout;
  result = result && tq_kv_layout_describe(
                         &buffer, &undersized_layout, layout_error,
                         sizeof(layout_error)) != TQ_STATUS_OK &&
           std::memcmp(&undersized_layout, &undersized_before,
                       sizeof(undersized_layout)) == 0;

  TqAttentionExecutionDescriptor wrong_version{};
  wrong_version.struct_version =
      TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION + UINT32_C(1);
  wrong_version.struct_bytes = sizeof(wrong_version);
  const TqAttentionExecutionDescriptor wrong_version_before = wrong_version;
  result = result && tq_attention_execution_describe(
                         &online_call, 16, &wrong_version) != TQ_STATUS_OK &&
           std::memcmp(&wrong_version, &wrong_version_before,
                       sizeof(wrong_version)) == 0;

  result = result && sizeof(TqKvLayoutDescriptor) ==
                         TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES &&
           sizeof(TqAttentionExecutionDescriptor) ==
               TQ_ATTENTION_EXECUTION_DESCRIPTOR_V1_BYTES &&
           offsetof(TqKvLayoutDescriptor, packed_k) == 64 &&
           offsetof(TqAttentionExecutionDescriptor,
                    dense_kv_materialization_bytes) == 48;

  std::printf(
      "CPU_FOUNDATION encoding=%s rel_rms=%.9g planes=%u executes=%u "
      "dense_kv_bytes=%llu pass=%d\n",
      tq4 ? "tq4" : "fp16", relative_rms,
      layout.persistent_plane_count, execution.graph_executes_per_layer,
      static_cast<unsigned long long>(
          execution.dense_kv_materialization_bytes),
      result ? 1 : 0);
  if (tq4) {
    tq_test_tq4_free(cache);
  } else {
    tq_test_fp16_free(cache);
  }
  std::remove(path.c_str());
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string root = argv[1];
  const bool fp16 = run_case(false, root + "/fp16.bin");
  const bool tq4 = run_case(true, root + "/tq4.bin");
  return fp16 && tq4 ? 0 : 1;
}
