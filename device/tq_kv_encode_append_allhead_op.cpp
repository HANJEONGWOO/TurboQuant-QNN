// =============================================================================
// One-op, all-KV-head TurboQuant Encode-and-Append kernels.
//
// Unlike TqKvAppend{Fp16,Tq4}, which accepts one K-or-V head vector, these
// kernels accept the complete K and V tensors for one decoder layer and write
// the application-owned CURRENT_PACKED layer planes directly.  The graph has
// exactly one custom-op node.  Position is an explicit scalar because the
// output tensors cover the complete persistent KV plane.
//
// Input K/V layout: [1, rows, kv_heads, head_dim] (the runner's native order).
// Output layout:    [1, kv_heads, max_tokens, packed_width].
// =============================================================================
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"
#include "tq_tq4_raw_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef TQ_EA_MAX_DIM
#define TQ_EA_MAX_DIM 256
#endif

namespace {

bool scalar_i32(const QHPI_Tensor* tensor, int32_t* value) {
  if (tensor == nullptr || value == nullptr) return false;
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
  if (num_inputs != 3 || num_outputs != 2) return 1;
  const float* key =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const float* value =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[1]));
  auto* packed_key =
      static_cast<Float16*>(qhpi_tensor_raw_data(outputs[0]));
  auto* packed_value =
      static_cast<Float16*>(qhpi_tensor_raw_data(outputs[1]));
  if (key == nullptr || value == nullptr || packed_key == nullptr ||
      packed_value == nullptr) {
    return 1;
  }

  const QHPI_Shape input_shape = qhpi_tensor_shape(inputs[0]);
  const QHPI_Shape output_shape = qhpi_tensor_shape(outputs[0]);
  const uint32_t rows = static_cast<uint32_t>(input_shape.dims[1]);
  const uint32_t kv_heads = static_cast<uint32_t>(input_shape.dims[2]);
  const uint32_t head_dim = static_cast<uint32_t>(input_shape.dims[3]);
  const uint32_t max_tokens = static_cast<uint32_t>(output_shape.dims[2]);
  int32_t position_i32 = 0;
  if (!scalar_i32(inputs[2], &position_i32) || position_i32 < 0) return 1;
  const uint32_t position = static_cast<uint32_t>(position_i32);
  if (rows == 0 || kv_heads == 0 || head_dim == 0 ||
      position > max_tokens || rows > max_tokens - position) {
    return 1;
  }
  const uint32_t num_slices = qhpi_num_slices(runtime);
  const uint32_t slice = qhpi_slice_number(runtime);
  if (num_slices == 0 || slice >= num_slices) return 1;

  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t head = slice; head < kv_heads; head += num_slices) {
      const size_t input_base =
          (static_cast<size_t>(row) * kv_heads + head) * head_dim;
      const size_t output_base =
          (static_cast<size_t>(head) * max_tokens + position + row) * head_dim;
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
  if (num_inputs != 9 || num_outputs != 4) return 1;
  const float* key =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const float* value =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[1]));
  const float* transforms[6];
  for (uint32_t index = 0; index < 6; ++index) {
    transforms[index] =
        static_cast<const float*>(qhpi_tensor_raw_data(inputs[2 + index]));
    if (transforms[index] == nullptr) return 1;
  }
  auto* packed_key =
      static_cast<uint8_t*>(qhpi_tensor_raw_data(outputs[0]));
  auto* packed_value =
      static_cast<uint8_t*>(qhpi_tensor_raw_data(outputs[1]));
  auto* key_norm =
      static_cast<Float16*>(qhpi_tensor_raw_data(outputs[2]));
  auto* value_norm =
      static_cast<Float16*>(qhpi_tensor_raw_data(outputs[3]));
  if (key == nullptr || value == nullptr || packed_key == nullptr ||
      packed_value == nullptr || key_norm == nullptr || value_norm == nullptr) {
    return 1;
  }

  const QHPI_Shape input_shape = qhpi_tensor_shape(inputs[0]);
  const QHPI_Shape output_shape = qhpi_tensor_shape(outputs[0]);
  const uint32_t rows = static_cast<uint32_t>(input_shape.dims[1]);
  const uint32_t kv_heads = static_cast<uint32_t>(input_shape.dims[2]);
  const uint32_t head_dim = static_cast<uint32_t>(input_shape.dims[3]);
  const uint32_t max_tokens = static_cast<uint32_t>(output_shape.dims[2]);
  if (head_dim == 0 || head_dim > TQ_EA_MAX_DIM ||
      (head_dim & (head_dim - 1)) != 0) {
    return 1;
  }
  int32_t position_i32 = 0;
  if (!scalar_i32(inputs[8], &position_i32) || position_i32 < 0) return 1;
  const uint32_t position = static_cast<uint32_t>(position_i32);
  if (rows == 0 || kv_heads == 0 || position > max_tokens ||
      rows > max_tokens - position) {
    return 1;
  }
  const TqTq4RawGeometry geometry = {
      rows, kv_heads, kv_heads, head_dim, max_tokens, position, -1};
  return tqKvEncodeAppendAllHeadTq4Raw(
      runtime, &geometry, transforms, key, value, packed_key, packed_value,
      key_norm, value_norm);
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
static QHPI_Tensor_Signature_v1 allhead_fp16_outputs[] = {
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only}};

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
    {QHPI_QUINT8, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_QUINT8, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct,
     QHPI_MemLoc_DDR_Only}};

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
     .min_outputs = 2,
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
     .min_outputs = 4,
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
}
