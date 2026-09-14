// Serialized decoder graph's state-safe Encode-and-Append + Attention op.
// Existing cache planes are read-only inputs. Each current-chunk/head output
// is written completely and bound by the adapter to its final cache slot.
// This remains correct if QNN materializes separate input/output buffers: no
// source-destructive alias, full-cache copy, or dense cache is required here.
#include "tq_tq4_raw_kernels.h"
#include "tq_kernel_diagnostic.h"

#include <cstdint>
#include <limits>

// The production package builder explicitly injects this option (default 1).
// Bare-source/host-shim builds retain the original automatic placement unless
// their build command selects DDR. Never silently fall back on missing SDK
// headers: DDR graph preparation requires the property registration below.
#ifndef TQ_EA_DDR_ONLY
#define TQ_EA_DDR_ONLY 0
#endif
#if TQ_EA_DDR_ONLY != 0 && TQ_EA_DDR_ONLY != 1
#error "TQ_EA_DDR_ONLY must be 0 or 1"
#endif

#if TQ_EA_DDR_ONLY && !defined(PREPARE_DISABLED)
#include <cstring>
#include <tuple>
#include <utility>
// QHPI example helpers and legacy prepare headers spell this same string
// macro differently. Preserve the caller's definition without relaxing errors.
#pragma push_macro("THIS_PKG_NAME_STR")
#undef THIS_PKG_NAME_STR
#include "HTP/core/tensor_info.h"
#pragma pop_macro("THIS_PKG_NAME_STR")
#endif

// Compile-time diagnostics only: normal packages incur no logging overhead.
#if defined(TQ_EA_RUNTIME_DIAGNOSTIC) && defined(__hexagon__)
#include "HTP/core/log.h"
#endif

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
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
  const auto diagnostic_entry = tq_kernel_diagnostic_clock();
#endif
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
#if defined(TQ_EA_RUNTIME_DIAGNOSTIC) && defined(__hexagon__)
  if (qhpi_slice_number(runtime) == 0) {
    rawlog("TQ_EA_RUNTIME slices=%u resources=%u query_mem=%u past_mem=%u current_mem=%u context_mem=%u\n",
         qhpi_num_slices(runtime), qhpi_thread_resources(runtime),
         qhpi_tensor_placement(inputs[0]), qhpi_tensor_placement(inputs[3]),
         qhpi_tensor_placement(outputs[0]), qhpi_tensor_placement(outputs[32]));
  }
#endif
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
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
  TqKernelDiagnostic diagnostic;
  diagnostic.start = diagnostic_entry;
  diagnostic.timer_reads = 1;
  diagnostic.encode_start = tq_kernel_diagnostic_tick(&diagnostic);
#endif
  const uint32_t status = tqKvEncodeAppendAllHeadTq4Raw(
      runtime, &geometry, transforms, key, value, nullptr, nullptr, nullptr,
      nullptr, &current);
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
  diagnostic.encode_end = tq_kernel_diagnostic_tick(&diagnostic);
  diagnostic.attention_start = tq_kernel_diagnostic_tick(&diagnostic);
  const uint32_t attention_status = status == QHPI_Success
      ? tqDecodeAttentionTq4RawDiagnostic(runtime, &geometry, transforms, query,
          packed_key, packed_value, key_norm, value_norm, context, nullptr, 0,
          &current, &diagnostic)
      : status;
  diagnostic.end = tq_kernel_diagnostic_tick(&diagnostic);
  tq_kernel_diagnostic_emit(diagnostic, geometry, packed_key,
                            qhpi_slice_number(runtime), qhpi_num_slices(runtime),
                            attention_status);
  return attention_status;
#else
  if (status != QHPI_Success) return status;
  // Both helpers partition by KV head; each slice consumes its own newly
  // encoded outputs and the read-only previous chunk. No barrier is needed.
  return tqDecodeAttentionTq4Raw(
      runtime, &geometry, transforms, query, packed_key, packed_value, key_norm,
      value_norm, context, nullptr, 0, &current);
#endif
}

// Split graph counterpart: the 32 current slots are explicit read-only
// inputs produced by TqKvEncodeAppendAllHeadTq4 in the same QNN graph.
// Only the wrapper changes; the attention arithmetic is the fused raw kernel.
extern "C" uint32_t tqDecodeAttentionTq4ChunkImpl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  if (num_inputs != 46 || num_outputs != 1 || inputs == nullptr ||
      outputs == nullptr || outputs[0] == nullptr ||
      qhpi_tensor_raw_data(outputs[0]) == nullptr) return 1;
  for (uint32_t i = 0; i < num_inputs; ++i) {
    if (inputs[i] == nullptr || qhpi_tensor_raw_data(inputs[i]) == nullptr) return 1;
  }
  const QHPI_Shape q = qhpi_tensor_shape(inputs[0]);
  const QHPI_Shape past = qhpi_tensor_shape(inputs[1]);
  if (q.rank != 4 || q.dims[0] != 1 || q.dims[1] == 0 || q.dims[1] > 128 ||
      q.dims[2] == 0 || q.dims[2] > 512 || q.dims[2] % kKvHeads != 0 ||
      q.dims[3] != 128 || past.rank != 4 || past.dims[2] == 0 ||
      past.dims[2] > std::numeric_limits<int32_t>::max()) return 1;
  const auto rows = static_cast<uint32_t>(q.dims[1]);
  const auto heads = static_cast<uint32_t>(q.dims[2]);
  const auto capacity = static_cast<uint32_t>(past.dims[2]);
  if (!shape4(inputs[1], 1, kKvHeads, capacity, 64) ||
      !shape4(inputs[2], 1, kKvHeads, capacity, 64) ||
      !shape4(inputs[3], 1, kKvHeads, capacity, 1) ||
      !shape4(inputs[4], 1, kKvHeads, capacity, 1) ||
      !shape4(outputs[0], 1, rows, heads, 128)) return 1;
  int32_t position = 0, sequence_length = 0, selector = -1;
  if (!scalar(inputs[11], &position) || position < 0 ||
      !scalar(inputs[12], &sequence_length) || sequence_length <= 0 ||
      !scalar(inputs[13], &selector) || selector != -1 ||
      static_cast<uint64_t>(position) + rows !=
          static_cast<uint32_t>(sequence_length) ||
      static_cast<uint32_t>(sequence_length) > capacity) return 1;
  const float* transforms[6];
  for (uint32_t i = 0; i < 6; ++i) {
    if (!shape4(inputs[5 + i], 1, 1, 1, i % 3 == 2 ? 16u : 128u)) return 1;
    transforms[i] = static_cast<const float*>(qhpi_tensor_raw_data(inputs[5 + i]));
  }
  TqTq4RawCurrent current{};
  for (uint32_t h = 0; h < kKvHeads; ++h) {
    if (!shape4(inputs[14 + h], 1, 1, rows, 64) ||
        !shape4(inputs[22 + h], 1, 1, rows, 64) ||
        !shape4(inputs[30 + h], 1, 1, rows, 1) ||
        !shape4(inputs[38 + h], 1, 1, rows, 1)) return 1;
    // RawCurrent is shared with the writer; the attention helper only reads it.
    current.packed_key[h] = static_cast<uint8_t*>(qhpi_tensor_raw_data(inputs[14 + h]));
    current.packed_value[h] = static_cast<uint8_t*>(qhpi_tensor_raw_data(inputs[22 + h]));
    current.key_norm[h] = static_cast<Float16*>(qhpi_tensor_raw_data(inputs[30 + h]));
    current.value_norm[h] = static_cast<Float16*>(qhpi_tensor_raw_data(inputs[38 + h]));
  }
  const TqTq4RawGeometry geometry = {
      rows, heads, kKvHeads, 128, capacity, static_cast<uint32_t>(position), selector};
  return tqDecodeAttentionTq4Raw(runtime, &geometry, transforms,
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0])),
      static_cast<const uint8_t*>(qhpi_tensor_raw_data(inputs[1])),
      static_cast<const uint8_t*>(qhpi_tensor_raw_data(inputs[2])),
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[3])),
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[4])),
      static_cast<float*>(qhpi_tensor_raw_data(outputs[0])), nullptr, 0, &current);
}

#if TQ_EA_DDR_ONLY
#define TQ_CHUNK_MEMORY QHPI_MemLoc_DDR_Only
#else
#define TQ_CHUNK_MEMORY QHPI_MemLoc_DDR_OR_TCM
#endif
#define TQ_CHUNK_SIG(type) \
  {type, QHPI_Layout_Flat4, QHPI_Storage_Direct, TQ_CHUNK_MEMORY}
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
static QHPI_Tensor_Signature_v1 split_inputs[] = {
    TQ_CHUNK_SIG(QHPI_Float32),
    TQ_CHUNK_SIG(QHPI_QUInt8), TQ_CHUNK_SIG(QHPI_QUInt8),
    TQ_CHUNK_SIG(QHPI_Float16), TQ_CHUNK_SIG(QHPI_Float16),
    TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32),
    TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32), TQ_CHUNK_SIG(QHPI_Float32),
    TQ_CHUNK_SIG(QHPI_Int32), TQ_CHUNK_SIG(QHPI_Int32), TQ_CHUNK_SIG(QHPI_Int32),
    TQ_CHUNK_SIG8(QHPI_QUInt8), TQ_CHUNK_SIG8(QHPI_QUInt8),
    TQ_CHUNK_SIG8(QHPI_Float16), TQ_CHUNK_SIG8(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 split_outputs[] = {TQ_CHUNK_SIG(QHPI_Float32)};
#undef TQ_CHUNK_SIG8
#undef TQ_CHUNK_SIG
#undef TQ_CHUNK_MEMORY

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
  static QHPI_Kernel_v1 split_kernel = chunk_kernel;
  split_kernel.function_name = THIS_PKG_NAME_STR "::tqDecodeAttentionTq4ChunkImpl";
  split_kernel.function = tqDecodeAttentionTq4ChunkImpl;
  split_kernel.min_inputs = 46;
  split_kernel.input_signature = split_inputs;
  split_kernel.min_outputs = 1;
  split_kernel.output_signature = split_outputs;
  static QHPI_OpInfo_v1 split_op = chunk_op;
  split_op.name = THIS_PKG_NAME_STR "::TqDecodeAttentionTq4Chunk";
  split_op.kernels = &split_kernel;
  qhpi_register_ops_v1(1, &split_op, THIS_PKG_NAME_STR);
#if TQ_EA_DDR_ONLY && !defined(PREPARE_DISABLED)
  // A DDR-only kernel signature is a matcher, not a sufficient placement
  // directive: the centralized QNN pass otherwise inserts TCM conversions.
  // This prepare-only API exists in x86 QNN and Android libQnnHtpPrepare,
  // but not in the runtime-only V81 skel.
  DefProperties::TensorInfoBuilder properties(
      THIS_PKG_NAME_STR,
      DefProperties::Op("TqEncodeAppendAttentionTq4Chunk"));
  properties.num_outputs = 33;
  // NameSet's individual bitmap is only 32 bits. Its trailing-range form
  // covers all 33 outputs and 16 inputs without an index>=32 assertion.
  properties.is_flat.set_at_and_above(0);
  properties.is_main_memory.set_at_and_above(0);
  (void)hnnx::register_tensor_properties(THIS_PKG_NAME_STR, std::move(properties));
  DefProperties::TensorInfoBuilder split_properties(
      THIS_PKG_NAME_STR, DefProperties::Op("TqDecodeAttentionTq4Chunk"));
  split_properties.num_outputs = 1;
  split_properties.is_flat.set_at_and_above(0);
  split_properties.is_main_memory.set_at_and_above(0);
  (void)hnnx::register_tensor_properties(THIS_PKG_NAME_STR, std::move(split_properties));
#endif
}
