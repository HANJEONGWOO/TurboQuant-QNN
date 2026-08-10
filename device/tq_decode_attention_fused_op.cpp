// =============================================================================
// Phase-4 foundation: fused direct-packed decode attention for the V81 HTP.
//
// Each op invocation covers ONE decoder layer and ALL query/KV heads.  The K/V
// inputs are the complete application-owned planes [L,H,T,C], registered once
// by the adapter; layer/query_position/sequence_length are scalar inputs.  The
// kernel never reconstructs [T,H,D] FP16 K/V.  It loads one packed vector from
// a fixed token tile, decodes it locally, computes QK, and folds V into an
// online-softmax accumulator:
//
//   packed tile -> unpack/LUT -> QK -> online softmax -> PV
//
// Initial kernels are scalar-correctness baselines.  HVX vectorization is a
// later optimization and must preserve this memory/dispatch contract.
// =============================================================================
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#define TQ_ATTN_MAX_DIM 256
#define TQ_ATTN_TOKEN_TILE 16

namespace {

void tq_fwht(float* values, uint32_t dimension) {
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
      k_layers == 0 || k_heads == 0 || k_tokens == 0 ||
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
      layer_i32 < 0 || query_position_i32 < 0 || sequence_length_i32 <= 0) {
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

void tq_online_update(float score, const float* value, uint32_t head_dim,
                      float* running_max, float* running_sum,
                      float* accumulator) {
  const float next_max = score > *running_max ? score : *running_max;
  const float previous_weight = std::isfinite(*running_max)
                                    ? expf(*running_max - next_max)
                                    : 0.0f;
  const float current_weight = expf(score - next_max);
  for (uint32_t channel = 0; channel < head_dim; ++channel) {
    accumulator[channel] = accumulator[channel] * previous_weight +
                           value[channel] * current_weight;
  }
  *running_sum = *running_sum * previous_weight + current_weight;
  *running_max = next_max;
}

}  // namespace

extern "C" {

uint32_t tqDecodeAttentionFp16Impl(
    QHPI_RuntimeHandle*, uint32_t /*num_outputs*/, QHPI_Tensor** outputs,
    uint32_t /*num_inputs*/, const QHPI_Tensor* const* inputs) {
  const float* query = static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const Float16* packed_k =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[1]));
  const Float16* packed_v =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[2]));
  float* context = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));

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
  const uint32_t groups = query_heads / kv_heads;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  const size_t layer_stride =
      static_cast<size_t>(kv_heads) * max_tokens * head_dim;
  const size_t head_stride = static_cast<size_t>(max_tokens) * head_dim;

  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t allowed = query_position + row + 1;
    for (uint32_t query_head = 0; query_head < query_heads; ++query_head) {
      const uint32_t kv_head = query_head / groups;
      const float* q = query +
          (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
      float* out = context +
          (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
      for (uint32_t channel = 0; channel < head_dim; ++channel) out[channel] = 0.0f;
      float running_max = -std::numeric_limits<float>::infinity();
      float running_sum = 0.0f;
      for (uint32_t tile = 0; tile < allowed; tile += TQ_ATTN_TOKEN_TILE) {
        const uint32_t tile_end =
            tile + TQ_ATTN_TOKEN_TILE < allowed ? tile + TQ_ATTN_TOKEN_TILE : allowed;
        for (uint32_t token = tile; token < tile_end; ++token) {
          const size_t vector_offset = static_cast<size_t>(layer) * layer_stride +
              static_cast<size_t>(kv_head) * head_stride +
              static_cast<size_t>(token) * head_dim;
          float value[TQ_ATTN_MAX_DIM];
          float dot = 0.0f;
          for (uint32_t channel = 0; channel < head_dim; ++channel) {
            const float key_value = static_cast<float>(packed_k[vector_offset + channel]);
            value[channel] = static_cast<float>(packed_v[vector_offset + channel]);
            if (!std::isfinite(key_value) || !std::isfinite(value[channel])) return 2;
            dot += q[channel] * key_value;
          }
          tq_online_update(dot * scale, value, head_dim, &running_max,
                           &running_sum, out);
        }
      }
      if (!std::isfinite(running_sum) || running_sum <= 0.0f) return 2;
      for (uint32_t channel = 0; channel < head_dim; ++channel) {
        out[channel] /= running_sum;
        if (!std::isfinite(out[channel])) return 2;
      }
    }
  }
  return QHPI_Success;
}

uint32_t tqDecodeAttentionTq4Impl(
    QHPI_RuntimeHandle*, uint32_t /*num_outputs*/, QHPI_Tensor** outputs,
    uint32_t /*num_inputs*/, const QHPI_Tensor* const* inputs) {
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
  const uint32_t groups = query_heads / kv_heads;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  const size_t packed_layer_stride =
      static_cast<size_t>(kv_heads) * max_tokens * packed_bytes;
  const size_t packed_head_stride = static_cast<size_t>(max_tokens) * packed_bytes;
  const size_t norm_layer_stride = static_cast<size_t>(kv_heads) * max_tokens;
  const size_t norm_head_stride = max_tokens;

  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t allowed = query_position + row + 1;
    for (uint32_t query_head = 0; query_head < query_heads; ++query_head) {
      const uint32_t kv_head = query_head / groups;
      const float* q = query +
          (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
      float* out = context +
          (static_cast<size_t>(row) * query_heads + query_head) * head_dim;
      for (uint32_t channel = 0; channel < head_dim; ++channel) out[channel] = 0.0f;
      float running_max = -std::numeric_limits<float>::infinity();
      float running_sum = 0.0f;
      for (uint32_t tile = 0; tile < allowed; tile += TQ_ATTN_TOKEN_TILE) {
        const uint32_t tile_end =
            tile + TQ_ATTN_TOKEN_TILE < allowed ? tile + TQ_ATTN_TOKEN_TILE : allowed;
        for (uint32_t token = tile; token < tile_end; ++token) {
          const size_t packed_offset = static_cast<size_t>(layer) * packed_layer_stride +
              static_cast<size_t>(kv_head) * packed_head_stride +
              static_cast<size_t>(token) * packed_bytes;
          const size_t norm_offset = static_cast<size_t>(layer) * norm_layer_stride +
              static_cast<size_t>(kv_head) * norm_head_stride + token;
          float key[TQ_ATTN_MAX_DIM];
          float value[TQ_ATTN_MAX_DIM];
          for (uint32_t channel = 0; channel < head_dim; ++channel) {
            const uint8_t k_byte = packed_k[packed_offset + channel / 2];
            const uint8_t v_byte = packed_v[packed_offset + channel / 2];
            const uint8_t k_index =
                (channel & 1u) == 0 ? k_byte & 0x0f : k_byte >> 4;
            const uint8_t v_index =
                (channel & 1u) == 0 ? v_byte & 0x0f : v_byte >> 4;
            key[channel] = k_codebook[k_index] * k_signs_out[channel];
            value[channel] = v_codebook[v_index] * v_signs_out[channel];
          }
          tq_fwht(key, head_dim);
          tq_fwht(value, head_dim);
          const float k_scale = static_cast<float>(k_norm[norm_offset]);
          const float v_scale = static_cast<float>(v_norm[norm_offset]);
          if (!std::isfinite(k_scale) || !std::isfinite(v_scale)) return 2;
          float dot = 0.0f;
          for (uint32_t channel = 0; channel < head_dim; ++channel) {
            key[channel] *= k_signs_in[channel] * k_scale;
            value[channel] *= v_signs_in[channel] * v_scale;
            dot += q[channel] * key[channel];
          }
          tq_online_update(dot * scale, value, head_dim, &running_max,
                           &running_sum, out);
        }
      }
      if (!std::isfinite(running_sum) || running_sum <= 0.0f) return 2;
      for (uint32_t channel = 0; channel < head_dim; ++channel) {
        out[channel] /= running_sum;
        if (!std::isfinite(out[channel])) return 2;
      }
    }
  }
  return QHPI_Success;
}

}  // extern "C"

static QHPI_Tensor_Signature_v1 fp16_inputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};
static QHPI_Tensor_Signature_v1 fp16_outputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};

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
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};
static QHPI_Tensor_Signature_v1 tq4_outputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};

static QHPI_Kernel_v1 attention_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::tqDecodeAttentionFp16Impl",
     .function = tqDecodeAttentionFp16Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = false,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 6,
     .input_signature = fp16_inputs,
     .min_outputs = 1,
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
     .multithreaded = false,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 14,
     .input_signature = tq4_inputs,
     .min_outputs = 1,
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
