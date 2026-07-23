// Copyright (c) 2026.
//
// Stable Phase-2 CPU/HTP boundary for TurboQuant KV append and decode
// attention.  This header is deliberately C-compatible and contains only POD
// views with fixed-width scalar fields, so the same application-owned
// allocation can later be passed to a QNN HTP custom-op adapter without
// changing the caller contract.

#ifndef TURBOQUANT_CUSTOM_OP_API_H_
#define TURBOQUANT_CUSTOM_OP_API_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TQ_CUSTOM_OP_API_VERSION UINT32_C(1)
#define TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED UINT32_C(1)
#define TQ_CUSTOM_OP_ABI_ID "tq_custom_op_current_packed_v1"

enum {
  TQ_STATUS_OK = 0,
  TQ_STATUS_INVALID_ARGUMENT = 1,
  TQ_STATUS_EXECUTION_ERROR = 2,
};

enum {
  TQ_KV_ENCODING_TURBOQUANT4 = 4,
  TQ_KV_ENCODING_FLOAT16 = 16,
};

enum {
  TQ_ATTENTION_MASK_CAUSAL = 1,
};

typedef struct TqKvBufferDescriptor {
  uint32_t struct_version;
  uint32_t encoding;
  uint32_t semantics;
  uint32_t alignment;
  uint64_t allocation_identity;
  uint8_t* allocation_base;
  uint64_t allocation_bytes;
  uint8_t* header_metadata;
  uint8_t* sequence_metadata;
  uint8_t* packed_k_buffer;
  uint8_t* packed_v_buffer;
  uint8_t* k_metadata;
  uint8_t* v_metadata;
  uint64_t sequence_metadata_offset;
  uint64_t packed_k_offset;
  uint64_t packed_v_offset;
  uint64_t k_metadata_offset;
  uint64_t v_metadata_offset;
  uint64_t packed_head_stride;
  uint64_t packed_layer_stride;
  uint64_t metadata_head_stride;
  uint64_t metadata_layer_stride;
  uint32_t packed_token_bytes;
  uint32_t metadata_token_bytes;
  uint32_t num_layers;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t max_tokens;
} TqKvBufferDescriptor;

typedef struct TqAttentionMaskDescriptor {
  uint32_t kind;
  uint32_t query_position;
  uint32_t query_rows;
  uint32_t sequence_length;
} TqAttentionMaskDescriptor;

// Every query row reads every position committed before this invocation.
// Keep this count helper shared by CPU/HTP adapters and their log validators.
static inline uint32_t tq_expected_prior_vector_reads(
    uint32_t query_position, uint32_t query_rows, uint32_t query_heads,
    uint64_t* result) {
  const uint64_t query_positions =
      (uint64_t)query_position * (uint64_t)query_rows;
  if (result == 0 ||
      (query_heads != 0 &&
       query_positions > UINT64_MAX / (uint64_t)query_heads)) {
    return TQ_STATUS_INVALID_ARGUMENT;
  }
  *result = query_positions * (uint64_t)query_heads;
  return TQ_STATUS_OK;
}

typedef struct TqConstTensorF32 {
  const float* data;
  uint64_t element_count;
} TqConstTensorF32;

typedef struct TqMutableTensorF32 {
  float* data;
  uint64_t element_count;
} TqMutableTensorF32;

typedef struct TqTransformDescriptor {
  const float* signs_in;
  const float* signs_out;
  uint32_t signs_count;
  const float* codebook;
  uint32_t codebook_count;
} TqTransformDescriptor;

typedef struct TqKvAppendMetrics {
  uint64_t append_ns;
  uint64_t logical_append_bytes;
} TqKvAppendMetrics;

typedef struct TqDecodeAttentionMetrics {
  uint64_t score_key_ns;
  uint64_t value_ns;
  uint64_t logical_read_bytes;
  uint64_t prior_key_vectors;
  uint64_t prior_value_vectors;
  uint64_t prior_key_checksum;
  uint64_t prior_value_checksum;
} TqDecodeAttentionMetrics;

typedef struct TqKvAppendInvocation {
  const TqKvBufferDescriptor* kv_buffer;
  // K is already Qwen head-normalized and RoPE-rotated by the application.
  TqConstTensorF32 k_new;
  TqConstTensorF32 v_new;
  TqTransformDescriptor k_transform;
  TqTransformDescriptor v_transform;
  uint32_t layer;
  uint32_t position;
  uint32_t rows;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t collect_performance;
  TqKvAppendMetrics* metrics;
  char* error_message;
  uint64_t error_message_bytes;
} TqKvAppendInvocation;

typedef struct TqDecodeAttentionInvocation {
  const TqKvBufferDescriptor* kv_buffer;
  // Q is already Qwen head-normalized and RoPE-rotated by the application.
  TqConstTensorF32 query;
  TqMutableTensorF32 context;
  TqTransformDescriptor k_transform;
  TqTransformDescriptor v_transform;
  TqAttentionMaskDescriptor attention_mask;
  uint32_t layer;
  uint32_t query_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t collect_performance;
  TqDecodeAttentionMetrics* metrics;
  char* error_message;
  uint64_t error_message_bytes;
} TqDecodeAttentionInvocation;

typedef uint32_t (*TqKvAppendKernel)(const TqKvAppendInvocation* invocation);
typedef uint32_t (*TqDecodeAttentionKernel)(
    const TqDecodeAttentionInvocation* invocation);

// CPU reference kernels.  Append writes payload only.  Decode is read-only.
// The application must commit sequence metadata only after both return OK.
uint32_t tq_kv_append_cpu(const TqKvAppendInvocation* invocation);
uint32_t tq_decode_attention_cpu(
    const TqDecodeAttentionInvocation* invocation);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TURBOQUANT_CUSTOM_OP_API_H_
