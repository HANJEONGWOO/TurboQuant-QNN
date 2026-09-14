// =============================================================================
// Phase-4 foundation: fused direct-packed decode attention for the V81 HTP.
//
// Each op invocation covers ONE decoder layer and ALL query/KV heads.  The K/V
// inputs are one application-owned layer slice [1,H,T,C].  The adapter
// persistently registers every layer slice in the graph context and selects the
// actual layer's handles; the graph-local layer scalar is therefore always 0.
// query_position/sequence_length remain scalar inputs.  The
// kernel never reconstructs [T,H,D] FP16 K/V.  It loads one packed vector from
// a fixed token tile, decodes it locally, computes QK, and folds V into an
// online-softmax accumulator:
//
//   packed tile -> unpack/LUT -> QK -> online softmax -> PV
//
// K/V vectors are shared by a bounded row/GQA block.  QK/PV use strict-IEEE
// qfloat HVX on V81, with a compile-time scalar oracle retained for parity
// builds.  Both paths preserve the same ascending-token online schedule.
// =============================================================================
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"
#include "tq_tq4_raw_kernels.h"

#ifndef TQ_ATTN_PROFILE
#define TQ_ATTN_PROFILE 0
#endif
#include "tq_kernel_diagnostic.h"
#ifndef TQ_ATTN_HVX_MATH
#define TQ_ATTN_HVX_MATH 1
#endif
#ifndef TQ_ATTN_HVX_RECON
#define TQ_ATTN_HVX_RECON 0
#endif
#if defined(__hexagon__) && TQ_ATTN_HVX_RECON
#define TQ_ATTN_HVX_RECON_ACTIVE 1
#else
#define TQ_ATTN_HVX_RECON_ACTIVE 0
#endif
#if defined(__hexagon__) && TQ_ATTN_HVX_MATH
#define TQ_ATTN_HVX_MATH_ACTIVE 1
#else
#define TQ_ATTN_HVX_MATH_ACTIVE 0
#endif
#if TQ_ATTN_PROFILE && defined(__hexagon__)
#include "HAP_perf.h"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#define TQ_ATTN_MAX_DIM 256
#define TQ_ATTN_TOKEN_TILE 16
#ifndef TQ_ATTN_ROW_BLOCK
#define TQ_ATTN_ROW_BLOCK 4
#endif
#if TQ_ATTN_ROW_BLOCK != 1 && TQ_ATTN_ROW_BLOCK != 4 && \
    TQ_ATTN_ROW_BLOCK != 8 && TQ_ATTN_ROW_BLOCK != 16
#error "TQ_ATTN_ROW_BLOCK must be 1, 4, 8 or 16"
#endif
// Bounded per-slice row/GQA state: five FP32 words per row/head, hence
// 5/10/20 KiB for blocks 4/8/16 at the supported maximum 64 GQA group. Two
// additional decoded vectors use 2 KiB. Start device validation at block 8;
// block 16 is an experimental build, not an asserted stack-safe default.
#define TQ_ATTN_MAX_GQA_GROUP 64
#define TQ_ATTN_PROFILE_WORDS 9
#define TQ_ATTN_HVX_FLOAT_LANES 32

namespace {

void tq_fwht_scalar(float* values, uint32_t dimension) {
  for (uint32_t half = 1; half < dimension; half *= 2) {
    for (uint32_t block = 0; block < dimension; block += 2 * half) {
      for (uint32_t offset = 0; offset < half; ++offset) {
        const float left = values[block + offset];
        const float right = values[block + half + offset];
        values[block + offset] = left + right;
        values[block + half + offset] = left - right;
      }
    }
  }
  const float scale = 1.0f / sqrtf(static_cast<float>(dimension));
  for (uint32_t channel = 0; channel < dimension; ++channel) {
    values[channel] *= scale;
  }
}

#if TQ_ATTN_HVX_RECON_ACTIVE
// Unlike the QK reduction, every butterfly has precisely the scalar operand
// order. Convert back to IEEE FP32 at EVERY stage: keeping intermediate qfloat
// values would silently change the reconstruction contract.
void tq_fwht_hvx(float* values, uint32_t dimension) {
  alignas(128) static const uint32_t lanes[32] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
  const HVX_Vector lane_numbers = q6op_V_vldu_A(lanes);
  const HVX_Vector zero = Q6_V_vzero();
  for (uint32_t block = 0; block < dimension; block += 32) {
    HVX_Vector original = q6op_V_vldu_A(values + block);
    // The first five stages are independent across 32-channel blocks. Keep
    // those butterflies in registers; later stages still run in stage order.
    for (uint32_t half = 1; half < 32; half *= 2) {
      const HVX_Vector bit = Q6_V_vsplat_R(static_cast<int32_t>(half));
      const HVX_VectorPred lower = Q6_Q_vcmp_eq_VwVw(
          Q6_V_vand_VV(lane_numbers, bit), zero);
      const HVX_Vector route = Q6_V_vsplat_R(
          static_cast<int32_t>(half * UINT32_C(0x04040404)));
      const HVX_Vector partner = Q6_V_vrdelta_VV(original, route);
      const HVX_Vector left = Q6_V_vmux_QVV(lower, original, partner);
      const HVX_Vector right = Q6_V_vmux_QVV(lower, partner, original);
      const HVX_Vector sum = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vadd_VsfVsf(left, right));
      const HVX_Vector difference = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vsub_VsfVsf(left, right));
      original = Q6_V_vmux_QVV(lower, sum, difference);
    }
    q6op_vstu_AV(values + block, original);
  }
  for (uint32_t half = 32; half < dimension; half *= 2) {
    for (uint32_t block = 0; block < dimension; block += 2 * half) {
      for (uint32_t offset = 0; offset < half; offset += 32) {
        const HVX_Vector left = q6op_V_vldu_A(values + block + offset);
        const HVX_Vector right = q6op_V_vldu_A(values + block + half + offset);
        q6op_vstu_AV(values + block + offset, Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_VsfVsf(left, right)));
        q6op_vstu_AV(values + block + half + offset, Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vsub_VsfVsf(left, right)));
      }
    }
  }
  const HVX_Vector scale = q6op_V_vsplat_float32(
      1.0f / sqrtf(static_cast<float>(dimension)));
  for (uint32_t channel = 0; channel < dimension; channel += 32) {
    q6op_vstu_AV(values + channel, Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(q6op_V_vldu_A(values + channel), scale)));
  }
}
#endif

void tq_fwht(float* values, uint32_t dimension) {
#if TQ_ATTN_HVX_RECON_ACTIVE
  if (dimension >= 32 && dimension % 32 == 0) {
    tq_fwht_hvx(values, dimension);
    return;
  }
#endif
  tq_fwht_scalar(values, dimension);
}

void tq_reconstruction_scale(float* values, const float* signs, float scale,
                              uint32_t dimension) {
#if TQ_ATTN_HVX_RECON_ACTIVE
  if (dimension % 32 == 0) {
    const HVX_Vector norm = q6op_V_vsplat_float32(scale);
    for (uint32_t channel = 0; channel < dimension; channel += 32) {
      // Retain values *= (sign * norm), including the inner rounding step.
      const HVX_Vector signed_norm = Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vmpy_VsfVsf(q6op_V_vldu_A(signs + channel), norm));
      q6op_vstu_AV(values + channel, Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vmpy_VsfVsf(q6op_V_vldu_A(values + channel), signed_norm)));
    }
    return;
  }
#endif
  for (uint32_t channel = 0; channel < dimension; ++channel) {
    values[channel] *= signs[channel] * scale;
  }
}

struct TqReconstructionCodebook {
  const float* scalar;
#if TQ_ATTN_HVX_RECON_ACTIVE
  HVX_Vector table;
#endif
};

TqReconstructionCodebook tq_reconstruction_codebook(const float* codebook) {
  TqReconstructionCodebook result;
  result.scalar = codebook;
#if TQ_ATTN_HVX_RECON_ACTIVE
  // Codebook storage is exactly 16 FP32 entries: never issue a 128-byte load
  // directly from that 64-byte application tensor. Prepare one padded table
  // per invocation, shared by all token reconstructions on this HTP slice.
  alignas(128) uint8_t bytes[128];
  const uint8_t* source = reinterpret_cast<const uint8_t*>(codebook);
  // vlut32's 64-entry two-bank table uses every other physical byte. Repeat
  // each FP32 storage byte in both positions, rather than assuming a flat LUT.
  for (uint32_t index = 0; index < 64; ++index) {
    bytes[2 * index] = source[index];
    bytes[2 * index + 1] = source[index];
  }
  result.table = q6op_V_vldu_A(bytes);
#endif
  return result;
}

void tq_unpack_signed(const uint8_t* packed,
                       const TqReconstructionCodebook& codebook,
                       const float* signs, uint32_t dimension, float* values) {
#if TQ_ATTN_HVX_RECON_ACTIVE
  if (dimension % 32 == 0) {
    const HVX_Vector nibbles = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector byte_offsets = Q6_V_vsplat_R(0x03020100);
    alignas(128) uint8_t bytes[128] = {};
    for (uint32_t channel = 0; channel < dimension; channel += 32) {
      // A packed token may end exactly at its allocation boundary. This
      // fixed 16-byte copy deliberately avoids reading the following token.
      std::memcpy(bytes, packed + channel / 2, 16);
      const HVX_Vector source = q6op_V_vldu_A(bytes);
      const HVX_Vector low = Q6_V_vand_VV(source, nibbles);
      const HVX_Vector high = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(source, 4), nibbles);
      const HVX_Vector indices = Q6_V_lo_W(Q6_W_vshuff_VVR(high, low, -1));
      const HVX_Vector twice = Q6_V_lo_W(Q6_W_vshuff_VVR(indices, indices, -1));
      const HVX_Vector four = Q6_V_lo_W(Q6_W_vshuff_VVR(twice, twice, -2));
      const HVX_Vector lookup = Q6_Vw_vadd_VwVw(
          Q6_Vw_vasl_VwR(four, 2), byte_offsets);
      HVX_Vector decoded = Q6_Vb_vlut32_VbVbI(lookup, codebook.table, 0);
      decoded = Q6_Vb_vlut32or_VbVbVbI(decoded, lookup, codebook.table, 1);
      q6op_vstu_AV(values + channel, Q6_Vsf_equals_Vqf32(
          Q6_Vqf32_vmpy_VsfVsf(decoded, q6op_V_vldu_A(signs + channel))));
    }
    return;
  }
#endif
  for (uint32_t channel = 0; channel < dimension; ++channel) {
    const uint8_t byte = packed[channel / 2];
    const uint8_t index = (channel & 1u) == 0 ? byte & 0x0f : byte >> 4;
    values[channel] = codebook.scalar[index] * signs[channel];
  }
}

bool tq_shape4(const QHPI_Tensor* tensor, uint32_t* d0, uint32_t* d1,
               uint32_t* d2, uint32_t* d3) {
  const QHPI_Shape shape = qhpi_tensor_shape(tensor);
  if (shape.rank != 4) return false;
  *d0 = static_cast<uint32_t>(shape.dims[0]);
  *d1 = static_cast<uint32_t>(shape.dims[1]);
  *d2 = static_cast<uint32_t>(shape.dims[2]);
  *d3 = static_cast<uint32_t>(shape.dims[3]);
  return true;
}

bool tq_scalar(const QHPI_Tensor* tensor, int32_t* value) {
  uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  if (!tq_shape4(tensor, &d0, &d1, &d2, &d3) || d0 != 1 || d1 != 1 ||
      d2 != 1 || d3 != 1) {
    return false;
  }
  *value = *static_cast<const int32_t*>(qhpi_tensor_raw_data(tensor));
  return true;
}

bool tq_common_geometry(const QHPI_Tensor* query_tensor,
                        const QHPI_Tensor* packed_k_tensor,
                        const QHPI_Tensor* packed_v_tensor,
                        const QHPI_Tensor* layer_tensor,
                        const QHPI_Tensor* query_position_tensor,
                        const QHPI_Tensor* sequence_length_tensor,
                        uint32_t packed_coordinate_bytes, uint32_t* rows,
                        uint32_t* query_heads, uint32_t* kv_heads,
                        uint32_t* head_dim, uint32_t* layers,
                        uint32_t* max_tokens, uint32_t* layer,
                        uint32_t* query_position, uint32_t* sequence_length) {
  uint32_t query_batch = 0;
  if (!tq_shape4(query_tensor, &query_batch, rows, query_heads, head_dim) ||
      query_batch != 1 || *rows == 0 || *query_heads == 0 ||
      *head_dim == 0 || *head_dim > TQ_ATTN_MAX_DIM ||
      (*head_dim & (*head_dim - 1)) != 0) {
    return false;
  }
  uint32_t k_layers = 0, k_heads = 0, k_tokens = 0, k_coordinates = 0;
  uint32_t v_layers = 0, v_heads = 0, v_tokens = 0, v_coordinates = 0;
  if (!tq_shape4(packed_k_tensor, &k_layers, &k_heads, &k_tokens,
                 &k_coordinates) ||
      !tq_shape4(packed_v_tensor, &v_layers, &v_heads, &v_tokens,
                 &v_coordinates) ||
      k_layers != 1 || k_heads == 0 || k_tokens == 0 ||
      k_layers != v_layers || k_heads != v_heads || k_tokens != v_tokens ||
      k_coordinates != v_coordinates ||
      k_coordinates != packed_coordinate_bytes ||
      *query_heads % k_heads != 0) {
    return false;
  }
  int32_t layer_i32 = 0, query_position_i32 = 0, sequence_length_i32 = 0;
  if (!tq_scalar(layer_tensor, &layer_i32) ||
      !tq_scalar(query_position_tensor, &query_position_i32) ||
      !tq_scalar(sequence_length_tensor, &sequence_length_i32) ||
      layer_i32 != 0 || query_position_i32 < 0 || sequence_length_i32 <= 0) {
    return false;
  }
  *layers = k_layers;
  *kv_heads = k_heads;
  *max_tokens = k_tokens;
  *layer = static_cast<uint32_t>(layer_i32);
  *query_position = static_cast<uint32_t>(query_position_i32);
  *sequence_length = static_cast<uint32_t>(sequence_length_i32);
  return *layer < *layers && *sequence_length <= *max_tokens &&
         *sequence_length == *query_position + *rows;
}

struct TqOnlineWeights {
  float previous;
  float current;
};

bool tq_all_finite(const float* values, uint32_t count) {
  for (uint32_t index = 0; index < count; ++index) {
    if (!std::isfinite(values[index])) return false;
  }
  return true;
}

float tq_dot_scalar(const float* left, const float* right, uint32_t count) {
  float result = 0.0f;
  for (uint32_t index = 0; index < count; ++index) {
    result += left[index] * right[index];
  }
  return result;
}

#if TQ_ATTN_HVX_MATH_ACTIVE
// This reduction follows Qualcomm's qhblas_hvx_f_vector_dot_af reference.  The
// op-package build selects strict-ieee qfloat mode, so subnormals, infinities,
// NaNs and rounding retain IEEE behavior instead of the faster lossy mode.
float tq_dot_hvx(const float* left, const float* right, uint32_t count) {
  HVX_Vector accumulator = Q6_V_vzero();
  const HVX_Vector zero = Q6_V_vzero();
  for (uint32_t index = 0; index < count;
       index += TQ_ATTN_HVX_FLOAT_LANES) {
    const HVX_Vector left_vector = q6op_V_vldu_A(left + index);
    const HVX_Vector right_vector = q6op_V_vldu_A(right + index);
    const HVX_Vector product =
        Q6_Vqf32_vmpy_VsfVsf(left_vector, right_vector);
    accumulator = Q6_Vqf32_vadd_Vqf32Vqf32(accumulator, product);
  }
  for (int shift = 64; shift >= 4; shift >>= 1) {
    const HVX_Vector ieee = Q6_Vsf_equals_Vqf32(accumulator);
    accumulator = Q6_Vqf32_vadd_Vqf32Vsf(
        accumulator, Q6_V_vlalign_VVR(ieee, zero, shift));
  }
  alignas(128) float reduced[TQ_ATTN_HVX_FLOAT_LANES];
  q6op_vstu_AV(reduced, Q6_Vsf_equals_Vqf32(accumulator));
  return reduced[TQ_ATTN_HVX_FLOAT_LANES - 1];
}
#endif

float tq_dot(const float* left, const float* right, uint32_t count) {
#if TQ_ATTN_HVX_MATH_ACTIVE
  if ((count % TQ_ATTN_HVX_FLOAT_LANES) == 0) {
    return tq_dot_hvx(left, right, count);
  }
#endif
  return tq_dot_scalar(left, right, count);
}

bool tq_load_fp16_vector(const Float16* source, uint32_t count,
                         float* destination) {
#if TQ_ATTN_HVX_MATH_ACTIVE
  static_assert(sizeof(Float16) == sizeof(uint16_t),
                "Float16 must be the IEEE binary16 storage type");
  constexpr uint32_t kHalfLanes = 64;
  if ((count % kHalfLanes) == 0) {
    for (uint32_t index = 0; index < count; index += kHalfLanes) {
      const HVX_Vector packed = q6op_V_vldu_A(source + index);
      const HVX_VectorPair converted = Q6_Wsf_vcvt_Vhf(packed);
      // vcvt widening returns even half lanes in lo and odd half lanes in hi;
      // it is not a contiguous [0..31]/[32..63] split.  Interleave the pair
      // back to logical channel order before QK/PV consume it.
      const HVX_VectorPair ordered = Q6_W_vshuff_VVR(
          Q6_V_hi_W(converted), Q6_V_lo_W(converted), -4);
      q6op_vstu_AV(destination + index, Q6_V_lo_W(ordered));
      q6op_vstu_AV(destination + index + TQ_ATTN_HVX_FLOAT_LANES,
                   Q6_V_hi_W(ordered));
    }
    return tq_all_finite(destination, count);
  }
#endif
  for (uint32_t index = 0; index < count; ++index) {
    destination[index] = static_cast<float>(source[index]);
  }
  return tq_all_finite(destination, count);
}

TqOnlineWeights tq_online_weights(float score, float* running_max,
                                  float* running_sum) {
  const float next_max = score > *running_max ? score : *running_max;
  const float previous_weight = std::isfinite(*running_max)
                                    ? expf(*running_max - next_max)
                                    : 0.0f;
  const float current_weight = expf(score - next_max);
  *running_sum = *running_sum * previous_weight + current_weight;
  *running_max = next_max;
  return {previous_weight, current_weight};
}

void tq_pv_update(const TqOnlineWeights weights, const float* value,
                  uint32_t head_dim, float* accumulator) {
#if TQ_ATTN_HVX_MATH_ACTIVE
  if ((head_dim % TQ_ATTN_HVX_FLOAT_LANES) == 0) {
    const HVX_Vector previous = q6op_V_vsplat_float32(weights.previous);
    const HVX_Vector current = q6op_V_vsplat_float32(weights.current);
    for (uint32_t channel = 0; channel < head_dim;
         channel += TQ_ATTN_HVX_FLOAT_LANES) {
      const HVX_Vector old_value = q6op_V_vldu_A(accumulator + channel);
      const HVX_Vector new_value = q6op_V_vldu_A(value + channel);
      const HVX_Vector old_product =
          Q6_Vqf32_vmpy_VsfVsf(old_value, previous);
      const HVX_Vector new_product =
          Q6_Vqf32_vmpy_VsfVsf(new_value, current);
      const HVX_Vector sum =
          Q6_Vqf32_vadd_Vqf32Vqf32(old_product, new_product);
      q6op_vstu_AV(accumulator + channel, Q6_Vsf_equals_Vqf32(sum));
    }
    return;
  }
#endif
  for (uint32_t channel = 0; channel < head_dim; ++channel) {
    accumulator[channel] = accumulator[channel] * weights.previous +
                           value[channel] * weights.current;
  }
}

bool tq_normalize(float* values, uint32_t count, float denominator) {
#if TQ_ATTN_HVX_MATH_ACTIVE
  if ((count % TQ_ATTN_HVX_FLOAT_LANES) == 0) {
    const HVX_Vector reciprocal =
        q6op_V_vsplat_float32(1.0f / denominator);
    for (uint32_t index = 0; index < count;
         index += TQ_ATTN_HVX_FLOAT_LANES) {
      const HVX_Vector input = q6op_V_vldu_A(values + index);
      const HVX_Vector product = Q6_Vqf32_vmpy_VsfVsf(input, reciprocal);
      q6op_vstu_AV(values + index, Q6_Vsf_equals_Vqf32(product));
    }
    return tq_all_finite(values, count);
  }
#endif
  for (uint32_t index = 0; index < count; ++index) {
    values[index] /= denominator;
  }
  return tq_all_finite(values, count);
}

#if TQ_ATTN_PROFILE
#if defined(__hexagon__)
uint64_t tq_ticks() { return static_cast<uint64_t>(HAP_perf_get_qtimer_count()); }
#else
// The aarch64 op-package library is a graph-prepare/provider component; the
// attention implementation must execute on CDSP.  Returning zero makes any
// accidental CPU-target execution fail the adapter's profile validation.
uint64_t tq_ticks() { return 0; }
#endif
void tq_add_ticks(float* value, uint64_t start) {
  *value += static_cast<float>(tq_ticks() - start);
}
#endif

}  // namespace

extern "C" {

uint32_t tqDecodeAttentionFp16Impl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  static_cast<void>(runtime);
  if (num_inputs != 7 || num_outputs != (TQ_ATTN_PROFILE ? 2u : 1u)) return 1;
  const float* query = static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const Float16* packed_k =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[1]));
  const Float16* packed_v =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[2]));
  float* context = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));
#if TQ_ATTN_PROFILE
  auto* profile = static_cast<float*>(qhpi_tensor_raw_data(outputs[1]));
  for (uint32_t index = 0; index < TQ_ATTN_PROFILE_WORDS; ++index) profile[index] = 0;
  profile[0] = 1;                 // profile schema
  profile[1] = 19200000;          // qtimer frequency, Hz
  const uint64_t total_started = tq_ticks();
#endif

  uint32_t rows = 0, query_heads = 0, kv_heads = 0, head_dim = 0;
  uint32_t layers = 0, max_tokens = 0, layer = 0, query_position = 0;
  uint32_t sequence_length = 0;
  if (!tq_common_geometry(inputs[0], inputs[1], inputs[2], inputs[3],
                          inputs[4], inputs[5],
                          static_cast<uint32_t>(qhpi_tensor_shape(inputs[1]).dims[3]),
                          &rows, &query_heads, &kv_heads, &head_dim, &layers,
                          &max_tokens, &layer, &query_position,
                          &sequence_length) ||
      static_cast<uint32_t>(qhpi_tensor_shape(inputs[1]).dims[3]) != head_dim) {
    return 1;
  }
  int32_t query_head_selector = -1;
  if (!tq_scalar(inputs[6], &query_head_selector) ||
      query_head_selector < -1 ||
      query_head_selector >= static_cast<int32_t>(query_heads)) {
    return 1;
  }
  const uint32_t groups = query_heads / kv_heads;
  if (groups > TQ_ATTN_MAX_GQA_GROUP) return 1;
  const uint32_t group_begin = query_head_selector < 0
                                   ? 0u
                                   : static_cast<uint32_t>(query_head_selector) % groups;
  const uint32_t group_end = query_head_selector < 0 ? groups : group_begin + 1;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  const size_t head_stride = static_cast<size_t>(max_tokens) * head_dim;
#if TQ_ATTN_PROFILE
  const uint32_t num_slices = 1;
  const uint32_t slice = 0;
#else
  const uint32_t num_slices = qhpi_num_slices(runtime);
  const uint32_t slice = qhpi_slice_number(runtime);
  if (num_slices == 0 || slice >= num_slices) return 1;
#endif

  // Iterate KV heads first so each FP16 K/V vector is converted once and then
  // reused by every GQA head and up to TQ_ATTN_ROW_BLOCK query rows.  For every
  // individual output, tokens are still visited exactly once in ascending
  // order; online-softmax and PV therefore retain the scalar oracle schedule.
  for (uint32_t kv_head = slice; kv_head < kv_heads;
       kv_head += num_slices) {
    if (query_head_selector >= 0 &&
        kv_head != static_cast<uint32_t>(query_head_selector) / groups) {
      continue;
    }
    for (uint32_t row_base = 0; row_base < rows;
         row_base += TQ_ATTN_ROW_BLOCK) {
      const uint32_t block_rows =
          row_base + TQ_ATTN_ROW_BLOCK < rows ? TQ_ATTN_ROW_BLOCK
                                               : rows - row_base;
      float running_max[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];
      float running_sum[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];
      float scores[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];
      TqOnlineWeights weights[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];

      for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
        const uint32_t row = row_base + block_row;
        for (uint32_t group = group_begin; group < group_end; ++group) {
          const uint32_t query_head = kv_head * groups + group;
          float* out = context +
              (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
          for (uint32_t channel = 0; channel < head_dim; ++channel) {
            out[channel] = 0.0f;
          }
          running_max[block_row][group] =
              -std::numeric_limits<float>::infinity();
          running_sum[block_row][group] = 0.0f;
        }
      }

      const uint32_t block_allowed = query_position + row_base + block_rows;
      for (uint32_t tile = 0; tile < block_allowed;
           tile += TQ_ATTN_TOKEN_TILE) {
        const uint32_t tile_end = tile + TQ_ATTN_TOKEN_TILE < block_allowed
                                      ? tile + TQ_ATTN_TOKEN_TILE
                                      : block_allowed;
        for (uint32_t token = tile; token < tile_end; ++token) {
          const size_t vector_offset =
              static_cast<size_t>(kv_head) * head_stride +
              static_cast<size_t>(token) * head_dim;
          float key[TQ_ATTN_MAX_DIM];
          float value[TQ_ATTN_MAX_DIM];
#if TQ_ATTN_PROFILE
          uint64_t stage_started = tq_ticks();
#endif
          if (!tq_load_fp16_vector(packed_k + vector_offset, head_dim, key)) {
            return 2;
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[2], stage_started);
          stage_started = tq_ticks();
#endif
          for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
            const uint32_t row = row_base + block_row;
            const uint32_t allowed = query_position + row + 1;
            if (token >= allowed) continue;
            for (uint32_t group = group_begin; group < group_end; ++group) {
              const uint32_t query_head = kv_head * groups + group;
              const float* q = query +
                  (static_cast<size_t>(row) * query_heads + query_head) *
                      head_dim;
              scores[block_row][group] = tq_dot(q, key, head_dim) * scale;
            }
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[3], stage_started);
          stage_started = tq_ticks();
#endif
          for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
            const uint32_t row = row_base + block_row;
            const uint32_t allowed = query_position + row + 1;
            if (token >= allowed) continue;
            for (uint32_t group = group_begin; group < group_end; ++group) {
              weights[block_row][group] = tq_online_weights(
                  scores[block_row][group], &running_max[block_row][group],
                  &running_sum[block_row][group]);
            }
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[4], stage_started);
          stage_started = tq_ticks();
#endif
          if (!tq_load_fp16_vector(packed_v + vector_offset, head_dim, value)) {
            return 2;
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[5], stage_started);
          stage_started = tq_ticks();
#endif
          for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
            const uint32_t row = row_base + block_row;
            const uint32_t allowed = query_position + row + 1;
            if (token >= allowed) continue;
            for (uint32_t group = group_begin; group < group_end; ++group) {
              const uint32_t query_head = kv_head * groups + group;
              float* out = context +
                  (static_cast<size_t>(row) * query_heads + query_head) *
                      head_dim;
              tq_pv_update(weights[block_row][group], value, head_dim, out);
            }
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[6], stage_started);
#endif
        }
      }
      for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
        const uint32_t row = row_base + block_row;
        for (uint32_t group = group_begin; group < group_end; ++group) {
          const float sum = running_sum[block_row][group];
          if (!std::isfinite(sum) || sum <= 0.0f) return 2;
          const uint32_t query_head = kv_head * groups + group;
          float* out = context +
              (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
#if TQ_ATTN_PROFILE
          const uint64_t normalize_started = tq_ticks();
#endif
          if (!tq_normalize(out, head_dim, sum)) return 2;
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[7], normalize_started);
#endif
        }
      }
    }
  }
#if TQ_ATTN_PROFILE
  profile[8] = static_cast<float>(tq_ticks() - total_started);
#endif
  return QHPI_Success;
}

uint32_t tqDecodeAttentionTq4Impl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  static_cast<void>(runtime);
  if (num_inputs != 15 || num_outputs != (TQ_ATTN_PROFILE ? 2u : 1u)) return 1;
  const float* query = static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const uint8_t* packed_k =
      static_cast<const uint8_t*>(qhpi_tensor_raw_data(inputs[1]));
  const uint8_t* packed_v =
      static_cast<const uint8_t*>(qhpi_tensor_raw_data(inputs[2]));
  const Float16* k_norm =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[3]));
  const Float16* v_norm =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[4]));
  const float* k_signs_in =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[5]));
  const float* k_signs_out =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[6]));
  const float* k_codebook =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[7]));
  const float* v_signs_in =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[8]));
  const float* v_signs_out =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[9]));
  const float* v_codebook =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[10]));
  float* context = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));
#if TQ_ATTN_PROFILE
  auto* profile = static_cast<float*>(qhpi_tensor_raw_data(outputs[1]));
  for (uint32_t index = 0; index < TQ_ATTN_PROFILE_WORDS; ++index) profile[index] = 0;
  profile[0] = 1;
  profile[1] = 19200000;
  const uint64_t total_started = tq_ticks();
#endif

  uint32_t rows = 0, query_heads = 0, kv_heads = 0, head_dim = 0;
  uint32_t layers = 0, max_tokens = 0, layer = 0, query_position = 0;
  uint32_t sequence_length = 0;
  const uint32_t packed_bytes =
      static_cast<uint32_t>(qhpi_tensor_shape(inputs[1]).dims[3]);
  if (!tq_common_geometry(inputs[0], inputs[1], inputs[2], inputs[11],
                          inputs[12], inputs[13], packed_bytes, &rows,
                          &query_heads, &kv_heads, &head_dim, &layers,
                          &max_tokens, &layer, &query_position,
                          &sequence_length) ||
      packed_bytes * 2 != head_dim) {
    return 1;
  }
  int32_t query_head_selector = -1;
  if (!tq_scalar(inputs[14], &query_head_selector) ||
      query_head_selector < -1 ||
      query_head_selector >= static_cast<int32_t>(query_heads)) {
    return 1;
  }
  uint32_t norm_layers = 0, norm_heads = 0, norm_tokens = 0, norm_channels = 0;
  uint32_t vnorm_layers = 0, vnorm_heads = 0, vnorm_tokens = 0, vnorm_channels = 0;
  if (!tq_shape4(inputs[3], &norm_layers, &norm_heads, &norm_tokens,
                 &norm_channels) ||
      !tq_shape4(inputs[4], &vnorm_layers, &vnorm_heads, &vnorm_tokens,
                 &vnorm_channels) ||
      norm_layers != layers || norm_heads != kv_heads ||
      norm_tokens != max_tokens || norm_channels != 1 ||
      vnorm_layers != layers || vnorm_heads != kv_heads ||
      vnorm_tokens != max_tokens || vnorm_channels != 1) {
    return 1;
  }
  const TqTq4RawGeometry geometry = {
      rows, query_heads, kv_heads, head_dim, max_tokens, query_position,
      query_head_selector};
  const float* transforms[] = {k_signs_in, k_signs_out, k_codebook,
                               v_signs_in, v_signs_out, v_codebook};
  return tqDecodeAttentionTq4Raw(
      runtime, &geometry, transforms, query, packed_k, packed_v, k_norm,
      v_norm, context,
#if TQ_ATTN_PROFILE
      profile, total_started
#else
      nullptr, 0
#endif
  );
}

#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
uint32_t tqDecodeAttentionTq4RawDiagnostic(
#else
uint32_t tqDecodeAttentionTq4Raw(
#endif
    QHPI_RuntimeHandle* runtime, const TqTq4RawGeometry* geometry,
    const float* const* transforms, const float* query,
    const uint8_t* packed_k, const uint8_t* packed_v,
    const Float16* k_norm, const Float16* v_norm, float* context,
    float* profile, uint64_t total_started,
    const TqTq4RawCurrent* current
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
    , TqKernelDiagnostic* diagnostic
#endif
    ) {
  if (geometry == nullptr || transforms == nullptr || query == nullptr ||
      packed_k == nullptr || packed_v == nullptr || k_norm == nullptr ||
      v_norm == nullptr || context == nullptr) return 1;
  for (uint32_t index = 0; index < 6; ++index) {
    if (transforms[index] == nullptr) return 1;
  }
  const float* k_signs_in = transforms[0];
  const float* k_signs_out = transforms[1];
  const float* k_codebook = transforms[2];
  const float* v_signs_in = transforms[3];
  const float* v_signs_out = transforms[4];
  const float* v_codebook = transforms[5];
  const uint32_t rows = geometry->rows;
  const uint32_t query_heads = geometry->query_heads;
  const uint32_t kv_heads = geometry->kv_heads;
  const uint32_t head_dim = geometry->head_dim;
  const uint32_t max_tokens = geometry->max_tokens;
  const uint32_t query_position = geometry->position;
  const int32_t query_head_selector = geometry->query_head_selector;
  if (rows == 0 || kv_heads == 0 || query_heads == 0 ||
      query_heads % kv_heads != 0 || head_dim == 0 ||
      head_dim > TQ_ATTN_MAX_DIM || (head_dim & (head_dim - 1)) != 0 ||
      query_position > max_tokens || rows > max_tokens - query_position ||
      query_head_selector < -1 ||
      (query_head_selector >= 0 &&
       static_cast<uint32_t>(query_head_selector) >= query_heads)) return 1;
  if (current != nullptr) {
    if (kv_heads != 8) return 1;
    for (uint32_t head = 0; head < kv_heads; ++head) {
      if (current->packed_key[head] == nullptr ||
          current->packed_value[head] == nullptr ||
          current->key_norm[head] == nullptr ||
          current->value_norm[head] == nullptr) return 1;
    }
  }
  const uint32_t packed_bytes = head_dim / 2;
#if TQ_ATTN_PROFILE
  if (profile == nullptr) return 1;
  static_cast<void>(runtime);
#else
  static_cast<void>(profile);
  static_cast<void>(total_started);
#endif
  const uint32_t groups = query_heads / kv_heads;
  if (groups > TQ_ATTN_MAX_GQA_GROUP) return 1;
  const uint32_t group_begin = query_head_selector < 0
                                   ? 0u
                                   : static_cast<uint32_t>(query_head_selector) % groups;
  const uint32_t group_end = query_head_selector < 0 ? groups : group_begin + 1;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  const size_t packed_head_stride = static_cast<size_t>(max_tokens) * packed_bytes;
  const size_t norm_head_stride = max_tokens;
#if TQ_ATTN_PROFILE
  const uint32_t num_slices = 1;
  const uint32_t slice = 0;
#else
  const uint32_t num_slices = qhpi_num_slices(runtime);
  const uint32_t slice = qhpi_slice_number(runtime);
  if (num_slices == 0 || slice >= num_slices) return 1;
#endif

  const TqReconstructionCodebook k_lookup = tq_reconstruction_codebook(k_codebook);
  const TqReconstructionCodebook v_lookup = tq_reconstruction_codebook(v_codebook);

  // TQ4 reconstruction (especially the two FWHTs) is substantially more
  // expensive than QK/PV.  Process one KV head and a bounded row block at a
  // time so each packed token is reconstructed once, then reused by every GQA
  // query head and eligible row in the block.  Every output still observes
  // tokens in strictly ascending order, so its dot/online-softmax/PV operation
  // order is unchanged from the scalar oracle.  The context tensor itself is
  // the PV accumulator; only two decoded vectors and small fixed-size scalar
  // state live on the stack (there is no sequence-length scratch cache).
  for (uint32_t kv_head = slice; kv_head < kv_heads;
       kv_head += num_slices) {
    if (query_head_selector >= 0 &&
        kv_head != static_cast<uint32_t>(query_head_selector) / groups) {
      continue;
    }
    for (uint32_t row_base = 0; row_base < rows;
         row_base += TQ_ATTN_ROW_BLOCK) {
      const uint32_t block_rows =
          row_base + TQ_ATTN_ROW_BLOCK < rows ? TQ_ATTN_ROW_BLOCK
                                               : rows - row_base;
      float running_max[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];
      float running_sum[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];
      float scores[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];
      TqOnlineWeights weights[TQ_ATTN_ROW_BLOCK][TQ_ATTN_MAX_GQA_GROUP];

      for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
        const uint32_t row = row_base + block_row;
        for (uint32_t group = group_begin; group < group_end; ++group) {
          const uint32_t query_head = kv_head * groups + group;
          float* out = context +
              (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
          for (uint32_t channel = 0; channel < head_dim; ++channel) {
            out[channel] = 0.0f;
          }
          running_max[block_row][group] =
              -std::numeric_limits<float>::infinity();
          running_sum[block_row][group] = 0.0f;
        }
      }

      const uint32_t block_allowed = query_position + row_base + block_rows;
      for (uint32_t tile = 0; tile < block_allowed;
           tile += TQ_ATTN_TOKEN_TILE) {
        const uint32_t tile_end = tile + TQ_ATTN_TOKEN_TILE < block_allowed
                                      ? tile + TQ_ATTN_TOKEN_TILE
                                      : block_allowed;
        for (uint32_t token = tile; token < tile_end; ++token) {
          const size_t packed_offset =
              static_cast<size_t>(kv_head) * packed_head_stride +
              static_cast<size_t>(token) * packed_bytes;
          const size_t norm_offset =
              static_cast<size_t>(kv_head) * norm_head_stride + token;
          // Current vectors are read after quantization from this invocation's
          // fully written outputs, even if QNN materializes them internally.
          // Past vectors are read-only graph inputs; no prior/tail copy is
          // needed and no alias between QNN input/output buffers is assumed.
          const bool use_current = current != nullptr && token >= query_position;
          const size_t read_packed_offset = use_current ?
              static_cast<size_t>(token - query_position) * packed_bytes : packed_offset;
          const size_t read_norm_offset = use_current ?
              token - query_position : norm_offset;
          const uint8_t* read_k = use_current ? current->packed_key[kv_head] : packed_k;
          const uint8_t* read_v = use_current ? current->packed_value[kv_head] : packed_v;
          const Float16* read_kn = use_current ? current->key_norm[kv_head] : k_norm;
          const Float16* read_vn = use_current ? current->value_norm[kv_head] : v_norm;
          float key[TQ_ATTN_MAX_DIM];
          float value[TQ_ATTN_MAX_DIM];
#if TQ_ATTN_PROFILE
          uint64_t stage_started = tq_ticks();
#endif
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          uint64_t diagnostic_started = tq_kernel_diagnostic_tick(diagnostic);
#endif
          tq_unpack_signed(read_k + read_packed_offset, k_lookup,
                           k_signs_out, head_dim, key);
          tq_fwht(key, head_dim);
          const float k_scale = static_cast<float>(read_kn[read_norm_offset]);
          if (!std::isfinite(k_scale)) return 2;
          // Reconstruction is not complete until the inverse input sign and
          // per-vector norm have been applied.  Keep both operations in the
          // packed-K load/decode bucket; QK below is only the dot product.
          tq_reconstruction_scale(key, k_signs_in, k_scale, head_dim);
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          tq_kernel_diagnostic_add(diagnostic, TqKernelDiagnostic::kKey, diagnostic_started);
          if (diagnostic != nullptr) ++diagnostic->token_visits;
          diagnostic_started = tq_kernel_diagnostic_tick(diagnostic);
#endif
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[2], stage_started);
          stage_started = tq_ticks();
#endif
          for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
            const uint32_t row = row_base + block_row;
            const uint32_t allowed = query_position + row + 1;
            if (token >= allowed) continue;
            for (uint32_t group = group_begin; group < group_end; ++group) {
              const uint32_t query_head = kv_head * groups + group;
              const float* q = query +
                  (static_cast<size_t>(row) * query_heads + query_head) *
                      head_dim;
              scores[block_row][group] = tq_dot(q, key, head_dim) * scale;
            }
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[3], stage_started);
          stage_started = tq_ticks();
#endif
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          tq_kernel_diagnostic_add(diagnostic, TqKernelDiagnostic::kQk, diagnostic_started);
          diagnostic_started = tq_kernel_diagnostic_tick(diagnostic);
#endif
          for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
            const uint32_t row = row_base + block_row;
            const uint32_t allowed = query_position + row + 1;
            if (token >= allowed) continue;
            for (uint32_t group = group_begin; group < group_end; ++group) {
              weights[block_row][group] = tq_online_weights(
                  scores[block_row][group], &running_max[block_row][group],
                  &running_sum[block_row][group]);
            }
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[4], stage_started);
          stage_started = tq_ticks();
#endif
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          tq_kernel_diagnostic_add(diagnostic, TqKernelDiagnostic::kSoftmax, diagnostic_started);
          diagnostic_started = tq_kernel_diagnostic_tick(diagnostic);
#endif
          tq_unpack_signed(read_v + read_packed_offset, v_lookup,
                           v_signs_out, head_dim, value);
          tq_fwht(value, head_dim);
          const float v_scale = static_cast<float>(read_vn[read_norm_offset]);
          if (!std::isfinite(v_scale)) return 2;
          tq_reconstruction_scale(value, v_signs_in, v_scale, head_dim);
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          tq_kernel_diagnostic_add(diagnostic, TqKernelDiagnostic::kValue, diagnostic_started);
          diagnostic_started = tq_kernel_diagnostic_tick(diagnostic);
#endif
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[5], stage_started);
          stage_started = tq_ticks();
#endif
          for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
            const uint32_t row = row_base + block_row;
            const uint32_t allowed = query_position + row + 1;
            if (token >= allowed) continue;
            for (uint32_t group = group_begin; group < group_end; ++group) {
              const uint32_t query_head = kv_head * groups + group;
              float* out = context +
                  (static_cast<size_t>(row) * query_heads + query_head) *
                      head_dim;
              tq_pv_update(weights[block_row][group], value, head_dim, out);
            }
          }
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[6], stage_started);
#endif
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          tq_kernel_diagnostic_add(diagnostic, TqKernelDiagnostic::kPv, diagnostic_started);
#endif
        }
      }
      for (uint32_t block_row = 0; block_row < block_rows; ++block_row) {
        const uint32_t row = row_base + block_row;
        for (uint32_t group = group_begin; group < group_end; ++group) {
          const float sum = running_sum[block_row][group];
          if (!std::isfinite(sum) || sum <= 0.0f) return 2;
          const uint32_t query_head = kv_head * groups + group;
          float* out = context +
              (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
#if TQ_ATTN_PROFILE
          const uint64_t normalize_started = tq_ticks();
#endif
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          const auto diagnostic_normalize_started = tq_kernel_diagnostic_tick(diagnostic);
#endif
          if (!tq_normalize(out, head_dim, sum)) return 2;
#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
          tq_kernel_diagnostic_add(diagnostic, TqKernelDiagnostic::kNormalize,
                                    diagnostic_normalize_started);
          if (diagnostic != nullptr) ++diagnostic->normalizations;
#endif
#if TQ_ATTN_PROFILE
          tq_add_ticks(&profile[7], normalize_started);
#endif
        }
      }
    }
  }
#if TQ_ATTN_PROFILE
  profile[8] = static_cast<float>(tq_ticks() - total_started);
#endif
  return QHPI_Success;
}

#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
uint32_t tqDecodeAttentionTq4Raw(
    QHPI_RuntimeHandle* runtime, const TqTq4RawGeometry* geometry,
    const float* const* transforms, const float* query,
    const uint8_t* packed_k, const uint8_t* packed_v,
    const Float16* k_norm, const Float16* v_norm, float* context,
    float* profile, uint64_t total_started,
    const TqTq4RawCurrent* current) {
  return tqDecodeAttentionTq4RawDiagnostic(runtime, geometry, transforms, query,
      packed_k, packed_v, k_norm, v_norm, context, profile, total_started, current, nullptr);
}
#endif

}  // extern "C"

static QHPI_Tensor_Signature_v1 fp16_inputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};
static QHPI_Tensor_Signature_v1 fp16_outputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}
#if TQ_ATTN_PROFILE
    ,{QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}
#endif
};

static QHPI_Tensor_Signature_v1 tq4_inputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_QUInt8, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_QUInt8, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};
static QHPI_Tensor_Signature_v1 tq4_outputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}
#if TQ_ATTN_PROFILE
    ,{QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}
#endif
};

static QHPI_Kernel_v1 attention_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::tqDecodeAttentionFp16Impl",
     .function = tqDecodeAttentionFp16Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = TQ_ATTN_PROFILE ? false : true,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 7,
     .input_signature = fp16_inputs,
     .min_outputs = TQ_ATTN_PROFILE ? 2u : 1u,
     .output_signature = fp16_outputs,
     .cost_function = nullptr,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr},
    {.function_name = THIS_PKG_NAME_STR "::tqDecodeAttentionTq4Impl",
     .function = tqDecodeAttentionTq4Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = TQ_ATTN_PROFILE ? false : true,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 15,
     .input_signature = tq4_inputs,
     .min_outputs = TQ_ATTN_PROFILE ? 2u : 1u,
     .output_signature = tq4_outputs,
     .cost_function = nullptr,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr}};

static QHPI_OpInfo_v1 attention_ops[] = {
    {.name = THIS_PKG_NAME_STR "::TqDecodeAttentionFp16",
     .num_kernels = 1,
     .kernels = &attention_kernels[0],
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecodeAttentionTq4",
     .num_kernels = 1,
     .kernels = &attention_kernels[1],
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr}};

void register_tq_decode_attention_ops() {
  qhpi_register_ops_v1(2, attention_ops, THIS_PKG_NAME_STR);
}
