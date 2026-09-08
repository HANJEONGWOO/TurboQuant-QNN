// =============================================================================
// One-op, all-KV-head TurboQuant Encode-and-Append kernels.
//
// Unlike TqKvAppend{Fp16,Tq4}, which accepts one K-or-V head vector, these
// kernels accept the complete K and V tensors for one decoder layer and write
// fully written current-chunk/head outputs directly into their final slots.
// The graph has exactly one custom-op node. No output represents a complete
// cache plane: QNN may use detached output buffers without clobbering history.
//
// Input K/V layout: [1, rows, kv_heads, head_dim] (the runner's native order).
// Output layout:    one [1, 1, rows, packed_width] region per plane/head.
// =============================================================================
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"
#include "tq_tq4_raw_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

// Production package builds opt into the prepare-side placement declaration.
// Bare-source scalar shims need only the QHPI execution interface. Missing
// prepare headers must fail a production build, never silently skip placement.
#ifndef TQ_USE_TENSOR_PROPERTIES
#define TQ_USE_TENSOR_PROPERTIES 0
#endif
#if TQ_USE_TENSOR_PROPERTIES != 0 && TQ_USE_TENSOR_PROPERTIES != 1
#error "TQ_USE_TENSOR_PROPERTIES must be 0 or 1"
#endif
#if TQ_USE_TENSOR_PROPERTIES && !defined(PREPARE_DISABLED)
#include <cstring>
#include <tuple>
#include <utility>
// The legacy prepare header also defines the QHPI example package-name macro.
#pragma push_macro("THIS_PKG_NAME_STR")
#undef THIS_PKG_NAME_STR
#include "HTP/core/tensor_info.h"
#pragma pop_macro("THIS_PKG_NAME_STR")
#endif

#ifndef TQ_EA_MAX_DIM
#define TQ_EA_MAX_DIM 256
#endif

namespace {
constexpr uint32_t kSlotKvHeads = 8;

bool slot_shape(const QHPI_Tensor* tensor, uint32_t a, uint32_t b,
                uint32_t c, uint32_t d) {
  if (tensor == nullptr || qhpi_tensor_raw_data(tensor) == nullptr) return false;
  const QHPI_Shape shape = qhpi_tensor_shape(tensor);
  return shape.rank == 4 && shape.dims[0] == a && shape.dims[1] == b &&
         shape.dims[2] == c && shape.dims[3] == d;
}

bool scalar_i32(const QHPI_Tensor* tensor, int32_t* value) {
  if (!slot_shape(tensor, 1, 1, 1, 1) || value == nullptr) return false;
  const auto* raw =
      static_cast<const int32_t*>(qhpi_tensor_raw_data(tensor));
  if (raw == nullptr) return false;
  *value = raw[0];
  return true;
}

uint32_t encode_tq4_vector(const float* values, const float* signs_in,
                           const float* signs_out, const float* boundaries,
                           uint32_t head_dim, uint8_t* packed,
                           Float16* norm_meta) {
  float norm_squared = 0.0f;
  for (uint32_t channel = 0; channel < head_dim; ++channel) {
    const float value = values[channel];
    if (!std::isfinite(value)) return 2;
    norm_squared += value * value;
  }
  const float norm = sqrtf(norm_squared);
  if (!std::isfinite(norm)) return 2;

  float rotated[TQ_EA_MAX_DIM];
  if (norm <= 1.0e-12f) {
    for (uint32_t channel = 0; channel < head_dim; ++channel) {
      rotated[channel] = 0.0f;
    }
  } else {
    for (uint32_t channel = 0; channel < head_dim; ++channel) {
      rotated[channel] = values[channel] / norm * signs_in[channel];
    }
    for (uint32_t half = 1; half < head_dim; half *= 2) {
      for (uint32_t block = 0; block < head_dim; block += 2 * half) {
        for (uint32_t offset = 0; offset < half; ++offset) {
          const float left = rotated[block + offset];
          const float right = rotated[block + half + offset];
          rotated[block + offset] = left + right;
          rotated[block + half + offset] = left - right;
        }
      }
    }
    const float inverse_sqrt = 1.0f / sqrtf(static_cast<float>(head_dim));
    for (uint32_t channel = 0; channel < head_dim; ++channel) {
      rotated[channel] *= inverse_sqrt;
    }
    for (uint32_t channel = 0; channel < head_dim; ++channel) {
      rotated[channel] *= signs_out[channel];
    }
  }

  *norm_meta = Float16(norm > 65504.0f ? 65504.0f : norm);
  const uint32_t packed_bytes = head_dim / 2;
  for (uint32_t byte = 0; byte < packed_bytes; ++byte) packed[byte] = 0;
  for (uint32_t channel = 0; channel < head_dim; ++channel) {
    uint32_t code = 0;
    while (code < 15 && boundaries[code] < rotated[channel]) ++code;
    if ((channel & 1u) == 0) {
      packed[channel / 2] = static_cast<uint8_t>(code);
    } else {
      packed[channel / 2] |= static_cast<uint8_t>(code << 4);
    }
  }
  return QHPI_Success;
}

}  // namespace

extern "C" {

uint32_t tqKvEncodeAppendAllHeadFp16Impl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  if (num_inputs != 3 || num_outputs != 16 || inputs == nullptr ||
      outputs == nullptr || inputs[0] == nullptr) return 1;
  const QHPI_Shape input_shape = qhpi_tensor_shape(inputs[0]);
  if (input_shape.rank != 4 || input_shape.dims[1] == 0 ||
      input_shape.dims[1] > 128 || input_shape.dims[3] == 0 ||
      input_shape.dims[3] > TQ_EA_MAX_DIM) return 1;
  const uint32_t rows = static_cast<uint32_t>(input_shape.dims[1]);
  const uint32_t head_dim = static_cast<uint32_t>(input_shape.dims[3]);
  if (!slot_shape(inputs[0], 1, rows, kSlotKvHeads, head_dim) ||
      !slot_shape(inputs[1], 1, rows, kSlotKvHeads, head_dim)) return 1;
  const float* key =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const float* value =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[1]));
  int32_t position_i32 = 0;
  if (!scalar_i32(inputs[2], &position_i32) || position_i32 < 0) return 1;
  for (uint32_t index = 0; index < num_outputs; ++index)
    if (!slot_shape(outputs[index], 1, 1, rows, head_dim)) return 1;
  const uint32_t num_slices = qhpi_num_slices(runtime);
  const uint32_t slice = qhpi_slice_number(runtime);
  if (num_slices == 0 || slice >= num_slices) return 1;

  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t head = slice; head < kSlotKvHeads; head += num_slices) {
      auto* packed_key = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[head]));
      auto* packed_value = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[8 + head]));
      const size_t input_base =
          (static_cast<size_t>(row) * kSlotKvHeads + head) * head_dim;
      const size_t output_base = static_cast<size_t>(row) * head_dim;
      for (uint32_t channel = 0; channel < head_dim; ++channel) {
        float k = key[input_base + channel];
        float v = value[input_base + channel];
        if (!std::isfinite(k) || !std::isfinite(v)) return 2;
        k = k < -65504.0f ? -65504.0f : (k > 65504.0f ? 65504.0f : k);
        v = v < -65504.0f ? -65504.0f : (v > 65504.0f ? 65504.0f : v);
        packed_key[output_base + channel] = Float16(k);
        packed_value[output_base + channel] = Float16(v);
      }
    }
  }
  return QHPI_Success;
}

uint32_t tqKvEncodeAppendAllHeadTq4Impl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  if (num_inputs != 9 || num_outputs != 32 || inputs == nullptr ||
      outputs == nullptr || inputs[0] == nullptr) return 1;
  const QHPI_Shape input_shape = qhpi_tensor_shape(inputs[0]);
  if (input_shape.rank != 4 || input_shape.dims[1] == 0 ||
      input_shape.dims[1] > 128 || input_shape.dims[3] == 0 ||
      input_shape.dims[3] > TQ_EA_MAX_DIM) return 1;
  const uint32_t rows = static_cast<uint32_t>(input_shape.dims[1]);
  const uint32_t head_dim = static_cast<uint32_t>(input_shape.dims[3]);
  if (head_dim < 2 || (head_dim & (head_dim - 1)) != 0 ||
      !slot_shape(inputs[0], 1, rows, kSlotKvHeads, head_dim) ||
      !slot_shape(inputs[1], 1, rows, kSlotKvHeads, head_dim)) return 1;
  const float* key =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const float* value =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[1]));
  const float* transforms[6];
  for (uint32_t index = 0; index < 6; ++index) {
    if (!slot_shape(inputs[2 + index], 1, 1, 1,
                    index % 3 == 2 ? 16u : head_dim)) return 1;
    transforms[index] =
        static_cast<const float*>(qhpi_tensor_raw_data(inputs[2 + index]));
    if (transforms[index] == nullptr) return 1;
  }
  int32_t position_i32 = 0;
  if (!scalar_i32(inputs[8], &position_i32) || position_i32 < 0) return 1;
  TqTq4RawCurrent current{};
  for (uint32_t head = 0; head < kSlotKvHeads; ++head) {
    if (!slot_shape(outputs[head], 1, 1, rows, head_dim / 2) ||
        !slot_shape(outputs[8 + head], 1, 1, rows, head_dim / 2) ||
        !slot_shape(outputs[16 + head], 1, 1, rows, 1) ||
        !slot_shape(outputs[24 + head], 1, 1, rows, 1)) return 1;
    current.packed_key[head] = static_cast<uint8_t*>(qhpi_tensor_raw_data(outputs[head]));
    current.packed_value[head] = static_cast<uint8_t*>(qhpi_tensor_raw_data(outputs[8 + head]));
    current.key_norm[head] = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[16 + head]));
    current.value_norm[head] = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[24 + head]));
  }
  // Placement at the absolute position is enforced by the prepared output
  // bindings; this kernel sees only the current chunk, never historical slots.
  const TqTq4RawGeometry geometry = {
      rows, kSlotKvHeads, kSlotKvHeads, head_dim, rows, 0, -1};
  return tqKvEncodeAppendAllHeadTq4Raw(
      runtime, &geometry, transforms, key, value, nullptr, nullptr,
      nullptr, nullptr, &current);
}

uint32_t tqKvEncodeAppendAllHeadTq4Raw(
    QHPI_RuntimeHandle* runtime, const TqTq4RawGeometry* geometry,
    const float* const* transforms, const float* key, const float* value,
    uint8_t* packed_key, uint8_t* packed_value, Float16* key_norm,
    Float16* value_norm, const TqTq4RawCurrent* current) {
  if (geometry == nullptr || transforms == nullptr || key == nullptr ||
      value == nullptr ||
      (current == nullptr && (packed_key == nullptr || packed_value == nullptr ||
                             key_norm == nullptr || value_norm == nullptr))) return 1;
  for (uint32_t index = 0; index < 6; ++index) {
    if (transforms[index] == nullptr) return 1;
  }
  const uint32_t rows = geometry->rows;
  const uint32_t kv_heads = geometry->kv_heads;
  const uint32_t head_dim = geometry->head_dim;
  const uint32_t max_tokens = geometry->max_tokens;
  const uint32_t position = geometry->position;
  if (rows == 0 || kv_heads == 0 || head_dim == 0 ||
      head_dim > TQ_EA_MAX_DIM || (head_dim & (head_dim - 1)) != 0 ||
      position > max_tokens || rows > max_tokens - position) return 1;
  if (current != nullptr) {
    if (kv_heads != 8) return 1;
    for (uint32_t head = 0; head < kv_heads; ++head) {
      if (current->packed_key[head] == nullptr ||
          current->packed_value[head] == nullptr ||
          current->key_norm[head] == nullptr ||
          current->value_norm[head] == nullptr) return 1;
    }
  }
  const uint32_t num_slices = qhpi_num_slices(runtime);
  const uint32_t slice = qhpi_slice_number(runtime);
  if (num_slices == 0 || slice >= num_slices) return 1;

  float boundaries[2][15];
  for (uint32_t plane = 0; plane < 2; ++plane) {
    const float* codebook = transforms[plane * 3 + 2];
    for (uint32_t index = 0; index < 15; ++index) {
      boundaries[plane][index] =
          (codebook[index] + codebook[index + 1]) * 0.5f;
    }
  }
  const uint32_t packed_bytes = head_dim / 2;
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t head = slice; head < kv_heads; head += num_slices) {
      const size_t input_base =
          (static_cast<size_t>(row) * kv_heads + head) * head_dim;
      const size_t packed_base =
          (static_cast<size_t>(head) * max_tokens + position + row) *
          packed_bytes;
      const size_t norm_index =
          static_cast<size_t>(head) * max_tokens + position + row;
      uint8_t* key_output = current == nullptr ? packed_key + packed_base :
          current->packed_key[head] + static_cast<size_t>(row) * packed_bytes;
      uint8_t* value_output = current == nullptr ? packed_value + packed_base :
          current->packed_value[head] + static_cast<size_t>(row) * packed_bytes;
      Float16* key_norm_output = current == nullptr ? key_norm + norm_index :
          current->key_norm[head] + row;
      Float16* value_norm_output = current == nullptr ? value_norm + norm_index :
          current->value_norm[head] + row;
      uint32_t status = encode_tq4_vector(
          key + input_base, transforms[0], transforms[1], boundaries[0],
          head_dim, key_output, key_norm_output);
      if (status != QHPI_Success) return status;
      status = encode_tq4_vector(
          value + input_base, transforms[3], transforms[4], boundaries[1],
          head_dim, value_output, value_norm_output);
      if (status != QHPI_Success) return status;
    }
  }
  return QHPI_Success;
}

}  // extern "C"

static QHPI_Tensor_Signature_v1 allhead_fp16_inputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only}};
#define TQ_APPEND_SLOT_SIG(type) \
  {type, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}
#define TQ_APPEND_SLOT_SIG8(type) \
  TQ_APPEND_SLOT_SIG(type), TQ_APPEND_SLOT_SIG(type), TQ_APPEND_SLOT_SIG(type), TQ_APPEND_SLOT_SIG(type), \
  TQ_APPEND_SLOT_SIG(type), TQ_APPEND_SLOT_SIG(type), TQ_APPEND_SLOT_SIG(type), TQ_APPEND_SLOT_SIG(type)
static QHPI_Tensor_Signature_v1 allhead_fp16_outputs[] = {
    TQ_APPEND_SLOT_SIG8(QHPI_Float16), TQ_APPEND_SLOT_SIG8(QHPI_Float16)};

static QHPI_Tensor_Signature_v1 allhead_tq4_inputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only}};
static QHPI_Tensor_Signature_v1 allhead_tq4_outputs[] = {
    TQ_APPEND_SLOT_SIG8(QHPI_QUINT8), TQ_APPEND_SLOT_SIG8(QHPI_QUINT8),
    TQ_APPEND_SLOT_SIG8(QHPI_Float16), TQ_APPEND_SLOT_SIG8(QHPI_Float16)};
#undef TQ_APPEND_SLOT_SIG8
#undef TQ_APPEND_SLOT_SIG

static QHPI_Kernel_v1 allhead_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::tqKvEncodeAppendAllHeadFp16Impl",
     .function = tqKvEncodeAppendAllHeadFp16Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = true,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 3,
     .input_signature = allhead_fp16_inputs,
     .min_outputs = 16,
     .output_signature = allhead_fp16_outputs,
     .cost_function = nullptr,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr},
    {.function_name = THIS_PKG_NAME_STR "::tqKvEncodeAppendAllHeadTq4Impl",
     .function = tqKvEncodeAppendAllHeadTq4Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = true,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 9,
     .input_signature = allhead_tq4_inputs,
     .min_outputs = 32,
     .output_signature = allhead_tq4_outputs,
     .cost_function = nullptr,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr}};

static QHPI_OpInfo_v1 allhead_ops[] = {
    {.name = THIS_PKG_NAME_STR "::TqKvEncodeAppendAllHeadFp16",
     .num_kernels = 1,
     .kernels = &allhead_kernels[0],
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqKvEncodeAppendAllHeadTq4",
     .num_kernels = 1,
     .kernels = &allhead_kernels[1],
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr}};

void register_tq_kv_encode_append_allhead_ops() {
  qhpi_register_ops_v1(2, allhead_ops, THIS_PKG_NAME_STR);
#if TQ_USE_TENSOR_PROPERTIES && !defined(PREPARE_DISABLED)
  // DDR_Only in a QHPI signature constrains matching; it does not tell QNN's
  // placement pass to keep tensors out of TCM. Declare placement explicitly
  // for the 32-output TQ4 op. Keep the already validated FP16 path unchanged.
  // This API is exported by x86 and Android libQnnHtpPrepare, not the V81 skel.
  DefProperties::TensorInfoBuilder properties(
      THIS_PKG_NAME_STR,
      DefProperties::Op("TqKvEncodeAppendAllHeadTq4"));
  properties.num_outputs = 32;
  // The trailing range covers all outputs AND inputs, beyond the bitmap's
  // individual 32-operand limit. Do not replace this with per-index flags.
  properties.is_flat.set_at_and_above(0);
  properties.is_main_memory.set_at_and_above(0);
  (void)hnnx::register_tensor_properties(THIS_PKG_NAME_STR, std::move(properties));
#endif
}
