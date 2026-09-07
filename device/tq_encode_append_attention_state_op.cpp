// Serialized decoder graph's state-safe Encode-and-Append + Attention op.
// Existing cache planes are read-only inputs. Each current-chunk/head output
// is written completely and bound by the adapter to its final cache slot.
// This remains correct if QNN materializes separate input/output buffers: no
// source-destructive alias, full-cache copy, or dense cache is required here.
#include "tq_tq4_raw_kernels.h"

#include <cstdint>
#include <limits>

namespace {
constexpr uint32_t kKvHeads = 8;

bool shape4(const QHPI_Tensor* tensor, uint32_t d0, uint32_t d1,
            uint32_t d2, uint32_t d3) {
  if (tensor == nullptr) return false;
  const QHPI_Shape shape = qhpi_tensor_shape(tensor);
  return shape.rank == 4 && shape.dims[0] == d0 && shape.dims[1] == d1 &&
         shape.dims[2] == d2 && shape.dims[3] == d3;
}

bool scalar(const QHPI_Tensor* tensor, int32_t* value) {
  if (!shape4(tensor, 1, 1, 1, 1)) return false;
  const auto* data = static_cast<const int32_t*>(qhpi_tensor_raw_data(tensor));
  if (data == nullptr) return false;
  *value = data[0];
  return true;
}
}  // namespace

extern "C" uint32_t tqEncodeAppendAttentionTq4ChunkImpl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  // Inputs: Q/K/V, four read-only past planes, six transforms, position,
  // sequence length, selector. Outputs: K heads0..7, V heads0..7, K norms
  // heads0..7, V norms heads0..7, attention context.
  if (num_inputs != 16 || num_outputs != 33 || inputs == nullptr ||
      outputs == nullptr) return 1;
  for (uint32_t index = 0; index < num_inputs; ++index) {
    if (inputs[index] == nullptr || qhpi_tensor_raw_data(inputs[index]) == nullptr) return 1;
  }
  for (uint32_t index = 0; index < num_outputs; ++index) {
    if (outputs[index] == nullptr || qhpi_tensor_raw_data(outputs[index]) == nullptr) return 1;
  }
  const QHPI_Shape query_shape = qhpi_tensor_shape(inputs[0]);
  const QHPI_Shape past_shape = qhpi_tensor_shape(inputs[3]);
  if (query_shape.rank != 4 || query_shape.dims[0] != 1 ||
      query_shape.dims[1] == 0 || query_shape.dims[1] > 128 ||
      query_shape.dims[2] == 0 ||
      query_shape.dims[2] > std::numeric_limits<int32_t>::max() ||
      query_shape.dims[3] != 128 || past_shape.rank != 4 ||
      past_shape.dims[2] == 0 ||
      past_shape.dims[2] > std::numeric_limits<int32_t>::max()) return 1;
  const uint32_t rows = static_cast<uint32_t>(query_shape.dims[1]);
  const uint32_t query_heads = static_cast<uint32_t>(query_shape.dims[2]);
  const uint32_t head_dim = static_cast<uint32_t>(query_shape.dims[3]);
  const uint32_t capacity = static_cast<uint32_t>(past_shape.dims[2]);
  if (query_heads % kKvHeads != 0 || query_heads / kKvHeads > 64 ||
      !shape4(inputs[1], 1, rows, kKvHeads, head_dim) ||
      !shape4(inputs[2], 1, rows, kKvHeads, head_dim) ||
      !shape4(inputs[3], 1, kKvHeads, capacity, head_dim / 2) ||
      !shape4(inputs[4], 1, kKvHeads, capacity, head_dim / 2) ||
      !shape4(inputs[5], 1, kKvHeads, capacity, 1) ||
      !shape4(inputs[6], 1, kKvHeads, capacity, 1) ||
      !shape4(outputs[32], 1, rows, query_heads, head_dim)) return 1;
  int32_t position = 0, sequence_length = 0, selector = -1;
  if (!scalar(inputs[13], &position) || position < 0 ||
      !scalar(inputs[14], &sequence_length) || sequence_length <= 0 ||
      !scalar(inputs[15], &selector) || selector != -1 ||
      static_cast<uint64_t>(position) + rows !=
          static_cast<uint32_t>(sequence_length) ||
      static_cast<uint32_t>(sequence_length) > capacity) return 1;
  const float* transforms[6];
  for (uint32_t index = 0; index < 6; ++index) {
    if (!shape4(inputs[7 + index], 1, 1, 1,
                index % 3 == 2 ? 16u : head_dim)) return 1;
    transforms[index] =
        static_cast<const float*>(qhpi_tensor_raw_data(inputs[7 + index]));
  }
  TqTq4RawCurrent current{};
  for (uint32_t head = 0; head < kKvHeads; ++head) {
    if (!shape4(outputs[head], 1, 1, rows, head_dim / 2) ||
        !shape4(outputs[8 + head], 1, 1, rows, head_dim / 2) ||
        !shape4(outputs[16 + head], 1, 1, rows, 1) ||
        !shape4(outputs[24 + head], 1, 1, rows, 1)) return 1;
    current.packed_key[head] = static_cast<uint8_t*>(qhpi_tensor_raw_data(outputs[head]));
    current.packed_value[head] = static_cast<uint8_t*>(qhpi_tensor_raw_data(outputs[8 + head]));
    current.key_norm[head] = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[16 + head]));
    current.value_norm[head] = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[24 + head]));
  }
  const auto* query = static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const auto* key = static_cast<const float*>(qhpi_tensor_raw_data(inputs[1]));
  const auto* value = static_cast<const float*>(qhpi_tensor_raw_data(inputs[2]));
  const auto* packed_key = static_cast<const uint8_t*>(qhpi_tensor_raw_data(inputs[3]));
  const auto* packed_value = static_cast<const uint8_t*>(qhpi_tensor_raw_data(inputs[4]));
  const auto* key_norm = static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[5]));
  const auto* value_norm = static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[6]));
  auto* context = static_cast<float*>(qhpi_tensor_raw_data(outputs[32]));
  const TqTq4RawGeometry geometry = {
      rows, query_heads, kKvHeads, head_dim, capacity,
      static_cast<uint32_t>(position), selector};
  const uint32_t status = tqKvEncodeAppendAllHeadTq4Raw(
      runtime, &geometry, transforms, key, value, nullptr, nullptr, nullptr,
      nullptr, &current);
  if (status != QHPI_Success) return status;
  // Both helpers partition by KV head; each slice consumes its own newly
  // encoded outputs and the read-only previous chunk. No barrier is needed.
  return tqDecodeAttentionTq4Raw(
      runtime, &geometry, transforms, query, packed_key, packed_value, key_norm,
      value_norm, context, nullptr, 0, &current);
}

#define TQ_CHUNK_SIG(type) \
  {type, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_OR_TCM}
#define TQ_CHUNK_SIG8(type) \
  TQ_CHUNK_SIG(type), TQ_CHUNK_SIG(type), TQ_CHUNK_SIG(type), TQ_CHUNK_SIG(type), \
  TQ_CHUNK_SIG(type), TQ_CHUNK_SIG(type), TQ_CHUNK_SIG(type), TQ_CHUNK_SIG(type)
static QHPI_Tensor_Signature_v1 chunk_inputs[] = {
    TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32),
    TQ_CHUNK_SIG(QHPI_QUInt8), TQ_CHUNK_SIG(QHPI_QUInt8),
    TQ_CHUNK_SIG(QHPI_Float16), TQ_CHUNK_SIG(QHPI_Float16),
    TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32),
    TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32),
    TQ_CHUNK_SIG(QHPI_Int32), TQ_CHUNK_SIG(QHPI_Int32), TQ_CHUNK_SIG(QHPI_Int32)};
static QHPI_Tensor_Signature_v1 chunk_outputs[] = {
    TQ_CHUNK_SIG8(QHPI_QUInt8), TQ_CHUNK_SIG8(QHPI_QUInt8),
    TQ_CHUNK_SIG8(QHPI_Float16), TQ_CHUNK_SIG8(QHPI_Float16),
    TQ_CHUNK_SIG(QHPI_Float32)};
#undef TQ_CHUNK_SIG8
#undef TQ_CHUNK_SIG

static QHPI_Kernel_v1 chunk_kernel = {
    .function_name = THIS_PKG_NAME_STR "::tqEncodeAppendAttentionTq4ChunkImpl",
    .function = tqEncodeAppendAttentionTq4ChunkImpl,
    .resources = QHPI_RESOURCE_HVX,
    .source_destructive = false,
    .multithreaded = true,
    .variable_inputs = false,
    .variable_outputs = false,
    .min_inputs = 16,
    .input_signature = chunk_inputs,
    .min_outputs = 33,
    .output_signature = chunk_outputs,
    .cost_function = nullptr,
    .sync_block_size = 0,
    .precomputed_data_size = 0,
    .do_precomputation_function = nullptr,
    .function_with_precomputed_data = nullptr};
static QHPI_OpInfo_v1 chunk_op = {
    .name = THIS_PKG_NAME_STR "::TqEncodeAppendAttentionTq4Chunk",
    .num_kernels = 1,
    .kernels = &chunk_kernel,
    .early_rewrite = nullptr,
    .shape_required = nullptr,
    .shape_legalized = nullptr,
    .build_tile = nullptr,
    .late_rewrite = nullptr};

void register_tq_encode_append_attention_state_ops() {
  qhpi_register_ops_v1(1, &chunk_op, THIS_PKG_NAME_STR);
}
