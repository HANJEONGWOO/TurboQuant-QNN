// =============================================================================
// TqKvAppendTq4 -- Phase-3C HTP custom op: the tq4-lm-wht KV packing kernel.
//
// Byte-exact counterpart of the CPU tq_store_vector_cpu tq4 path
// (device/runtime/turboquant_full_model.cpp,
// TQ_KV_ENCODING_TURBOQUANT4), reproducing the
// EXACT FP32 arithmetic order so packed indices + FP16 norm are bit-identical:
//
//   1. non-finite check on every channel (fail closed)
//   2. norm^2 = sum_i v[i]*v[i]  (sequential)   ; norm = sqrtf(norm^2)
//   3-6. if norm > 1e-12: r[i] = v[i]/norm * signs_in[i];
//        fwht(r) = butterfly then r[i] *= 1/sqrtf(D);  r[i] *= signs_out[i]
//        (norm <= 1e-12 -> r stays all zero, exactly like the CPU early return)
//   7. boundaries[j] = (codebook[j]+codebook[j+1])*0.5f, j=0..14;
//      code = lower_bound(boundaries, r[ch])  (first boundary >= r[ch], else 15)
//   8. even channel -> low nibble, odd channel -> high nibble
//   9. norm metadata = Float16( min(norm, 65504) )  (== float_to_half)
//
// Inputs : [0] values   [1,1,rows,D] fp32
//          [1] signs_in  [1,1,1,D]    fp32
//          [2] signs_out [1,1,1,D]    fp32
//          [3] codebook  [1,1,1,16]   fp32
// Outputs: [0] packed    [1,1,rows,D/2] QUINT8 (raw nibble bytes)
//          [1] norm      [1,1,rows,1]   fp16
// The op processes `rows` independent head-vectors (M=1 decode / M=16 prefill).
// =============================================================================
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"
#include <cmath>

#define TQ4_MAX_DIM 256

extern "C" {
uint32_t tqKvAppendTq4Impl(QHPI_RuntimeHandle *, uint32_t /*num_outputs*/,
                           QHPI_Tensor **outputs, uint32_t /*num_inputs*/,
                           const QHPI_Tensor *const *inputs) {
  const float *values   = (const float *)qhpi_tensor_raw_data(inputs[0]);
  const float *signs_in = (const float *)qhpi_tensor_raw_data(inputs[1]);
  const float *signs_out= (const float *)qhpi_tensor_raw_data(inputs[2]);
  const float *codebook = (const float *)qhpi_tensor_raw_data(inputs[3]);
  uint8_t *packed       = (uint8_t *)qhpi_tensor_raw_data(outputs[0]);
  Float16 *norm_meta    = (Float16 *)qhpi_tensor_raw_data(outputs[1]);

  QHPI_Shape s = qhpi_tensor_shape(inputs[0]);
  const uint32_t rows = (uint32_t)s.dims[2];
  const uint32_t D    = (uint32_t)s.dims[3];
  if (D == 0 || D > TQ4_MAX_DIM || (D & (D - 1)) != 0) return 1;  // power-of-two guard
  const uint32_t packed_bytes = D / 2;

  // Lloyd-Max midpoint boundaries (same for every row).
  float boundaries[15];
  for (int j = 0; j < 15; ++j) boundaries[j] = (codebook[j] + codebook[j + 1]) * 0.5f;

  const float invsqrtD = 1.0f / sqrtf((float)D);

  for (uint32_t row = 0; row < rows; ++row) {
    const float *v = values + (size_t)row * D;
    // 1-2. non-finite check + norm
    float norm_squared = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
      if (!std::isfinite(v[i])) return 2;                 // fail closed
      norm_squared += v[i] * v[i];
    }
    const float norm = sqrtf(norm_squared);
    if (!std::isfinite(norm)) return 2;

    // 3-6. rotate (WHT sandwiched by signs), or all-zero when norm ~ 0
    float r[TQ4_MAX_DIM];
    if (norm <= 1.0e-12f) {
      for (uint32_t i = 0; i < D; ++i) r[i] = 0.0f;
    } else {
      for (uint32_t i = 0; i < D; ++i) r[i] = v[i] / norm * signs_in[i];
      for (uint32_t half = 1; half < D; half *= 2)
        for (uint32_t block = 0; block < D; block += 2 * half)
          for (uint32_t offset = 0; offset < half; ++offset) {
            const float left  = r[block + offset];
            const float right = r[block + half + offset];
            r[block + offset]        = left + right;
            r[block + half + offset] = left - right;
          }
      for (uint32_t i = 0; i < D; ++i) r[i] *= invsqrtD;
      for (uint32_t i = 0; i < D; ++i) r[i] *= signs_out[i];
    }

    // 9. norm metadata (Float16(min(norm,65504)) == CPU float_to_half)
    const float capped = (65504.0f < norm) ? 65504.0f : norm;
    norm_meta[row] = Float16(capped);

    // 7-8. quantize + nibble pack
    uint8_t *dst = packed + (size_t)row * packed_bytes;
    for (uint32_t b = 0; b < packed_bytes; ++b) dst[b] = 0;
    for (uint32_t ch = 0; ch < D; ++ch) {
      int code = 0;                                        // == std::lower_bound index
      while (code < 15 && boundaries[code] < r[ch]) ++code;
      if ((ch & 1u) == 0) dst[ch / 2] = (uint8_t)code;
      else dst[ch / 2] |= (uint8_t)(code << 4);
    }
  }
  return QHPI_Success;
}
}

static QHPI_Tensor_Signature_v1 tq4_in[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},   // values
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},   // signs_in
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},   // signs_out
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};  // codebook
static QHPI_Tensor_Signature_v1 tq4_out[] = {
    {QHPI_QUINT8,  QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},   // packed
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};  // norm

static QHPI_Kernel_v1 tq4_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::tqKvAppendTq4Impl",
     .function = tqKvAppendTq4Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = false,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 4,
     .input_signature = tq4_in,
     .min_outputs = 2,
     .output_signature = tq4_out,
     .cost_function = nullptr,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr}};

static QHPI_OpInfo_v1 tq4_ops[] = {
    {.name = THIS_PKG_NAME_STR "::TqKvAppendTq4",
     .num_kernels = 1,
     .kernels = tq4_kernels,
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr}};

void register_tq_kv_append_tq4_ops() {
  qhpi_register_ops_v1(1, tq4_ops, THIS_PKG_NAME_STR);
}
