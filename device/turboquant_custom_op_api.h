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

// Additive Phase-4 descriptors.  The Phase-2/3 invocation ABI above remains
// version 1 so existing artifacts and callers do not change.  Process-local
// HTP adapters may consume these size-versioned descriptors during prepare;
// they must never be persisted inside the application-owned KV allocation.
//
// Descriptor calls use an in/out header contract: the caller zero-initializes
// the descriptor, sets struct_version to the requested version and
// struct_bytes to the capacity it allocated.  The callee rejects unsupported
// versions/undersized buffers and never writes beyond that capacity.  New
// fields may only be appended; existing fields may not move or change meaning.
#define TQ_KV_LAYOUT_DESCRIPTOR_VERSION UINT32_C(1)
#define TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION UINT32_C(1)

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

enum {
  TQ_KV_PHYSICAL_LAYOUT_LHTC = 2,  // layer, head, token, packed coordinate
  TQ_KV_PHYSICAL_LAYOUT_LHTD = 3,  // layer, head, token, dense coordinate
};

enum {
  TQ_KV_LAYOUT_FLAG_SINGLE_ALLOCATION = UINT32_C(1) << 0,
  TQ_KV_LAYOUT_FLAG_CURRENT_PACKED = UINT32_C(1) << 1,
  TQ_KV_LAYOUT_FLAG_PERSISTENT_PLANES = UINT32_C(1) << 2,
  TQ_KV_LAYOUT_FLAG_DIRECT_PACKED_ATTENTION = UINT32_C(1) << 3,
  TQ_KV_LAYOUT_FLAG_HOT_COLD = UINT32_C(1) << 4,
  TQ_KV_LAYOUT_FLAG_MIXED_PRECISION = UINT32_C(1) << 5,
};

enum {
  TQ_ATTENTION_DISPATCH_ONE_LAYER_ALL_HEADS = 1,
  TQ_ATTENTION_KV_ACCESS_DIRECT_PACKED_TILES = 1,
  TQ_ATTENTION_SOFTMAX_ONLINE = 1,
};

typedef struct TqKvPlaneDescriptor {
  uint64_t offset;
  uint64_t bytes;
  uint64_t layer_stride;
  uint64_t head_stride;
  uint32_t token_bytes;
  uint32_t reserved0;
} TqKvPlaneDescriptor;

// Versioned physical-layout description used when an HTP session persistently
// registers the complete K/V storage (currently as per-layer slice handles).
// Version 1 describes the existing
// CURRENT_PACKED allocation without changing one byte of its physical layout.
// hot_window_tokens==0 means that no hot/cold split is active yet; the fields
// are present now so later layouts can be introduced by a descriptor-version
// bump rather than by changing the decoder-loop API.
typedef struct TqKvLayoutDescriptor {
  uint32_t struct_version;
  uint32_t struct_bytes;
  uint32_t cache_layout_version;
  uint32_t physical_layout;
  uint32_t flags;
  uint32_t token_block_size;
  uint32_t hot_window_tokens;
  uint32_t hot_encoding;
  uint32_t hot_bits;
  uint32_t cold_encoding;
  uint32_t cold_bits;
  uint32_t persistent_plane_count;
  uint64_t allocation_identity;
  uint64_t allocation_bytes;
  TqKvPlaneDescriptor packed_k;
  TqKvPlaneDescriptor packed_v;
  TqKvPlaneDescriptor k_metadata;
  TqKvPlaneDescriptor v_metadata;
  uint64_t reserved[8];
} TqKvLayoutDescriptor;

// One invocation represents exactly one decoder layer and all query/KV heads.
// The HTP graph is therefore submitted once per layer, not once per head.  A
// direct-packed implementation may materialize at most one KV tile; it must
// not allocate a dense [sequence_length, heads, head_dim] cache.
typedef struct TqAttentionExecutionDescriptor {
  uint32_t struct_version;
  uint32_t struct_bytes;
  uint32_t dispatch_granularity;
  uint32_t kv_access;
  uint32_t softmax_algorithm;
  uint32_t graph_executes_per_layer;
  uint32_t query_tile_rows;
  uint32_t kv_tile_tokens;
  uint32_t query_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t max_sequence_length;
  uint64_t dense_kv_materialization_bytes;
  uint64_t reserved[8];
} TqAttentionExecutionDescriptor;

// Frozen byte capacities for descriptor version 1.  Future descriptor
// versions must keep these prefixes ABI-compatible and use a new version
// constant/size rather than silently extending a v1 caller's write range.
#define TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES UINT32_C(288)
#define TQ_ATTENTION_EXECUTION_DESCRIPTOR_V1_BYTES UINT32_C(120)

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

// Phase-4 foundation helpers.  They validate the existing v1 invocation and
// produce additive, size-versioned prepare contracts for a future HTP adapter.
// Before calling, initialize output->struct_version and output->struct_bytes as
// described above.  On failure the caller buffer is left unchanged.
uint32_t tq_kv_layout_describe(
    const TqKvBufferDescriptor* buffer,
    TqKvLayoutDescriptor* layout,
    char* error_message,
    uint64_t error_message_bytes);
uint32_t tq_attention_execution_describe(
    const TqDecodeAttentionInvocation* invocation,
    uint32_t kv_tile_tokens,
    TqAttentionExecutionDescriptor* execution);

// Direct-packed, tiled CPU oracle for the Phase-4 HTP kernel.  It keeps the
// same swappable signature as tq_decode_attention_cpu, processes all heads in
// one call, and uses online softmax without reconstructing the full KV cache.
uint32_t tq_decode_attention_packed_online_cpu(
    const TqDecodeAttentionInvocation* invocation);

// Public target symbol for Phase 4.  The implementation is supplied by the
// HTP adapter once its op-package/model has been prepared.  Keeping the same
// function type preserves the upper decoder loop and commit contract.
uint32_t tq_decode_attention_htp(
    const TqDecodeAttentionInvocation* invocation);

// Dispatch granularity is an execution-plan property, not a KV-layout ABI
// property.  HEAD invokes the primitive once per logical head; LAYER invokes
// one graph containing every head primitive.  The CURRENT_PACKED descriptor
// and logical append/attention contracts remain identical in both modes.
enum TqExecutionGranularity {
  TQ_EXECUTION_GRANULARITY_HEAD = 0,
  TQ_EXECUTION_GRANULARITY_LAYER = 1
};

// Shared validation-only entry point used by the CPU kernel and HTP adapter.
// It performs no KV read and writes neither context nor sequence metadata.
uint32_t tq_decode_attention_validate(
    const TqDecodeAttentionInvocation* invocation);

// Process-local Phase-4 adapter lifecycle.  The model paths are fixed-shape
// graphs for M=1 and the active prefill/chunk row shape.  prepare() consumes
// the actual application-owned CURRENT_PACKED descriptor and persistently
// registers every K/V layer slice before inference starts.  Graph tensors have
// layer dimension 1; execute selects the real layer's handles and passes graph-
// local layer 0 without changing the public invocation/API.
uint32_t tq_decode_attention_htp_configure(
    const char* backend, const char* arm_package, const char* v81_package,
    const char* fp16_r1, const char* fp16_prefill, const char* tq4_r1,
    const char* tq4_prefill, char* error_message,
    uint64_t error_message_bytes);
// Joint append+attention mode adopts one explicit lease on the append adapter's
// prepared custom-op QNN runtime.  Ownership remains with append; attention
// shutdown destroys its contexts/memhandles and releases the lease first.  The
// append owner rejects reconfiguration and defers shutdown while leased.
uint32_t tq_decode_attention_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    const char* fp16_r1, const char* fp16_prefill, const char* tq4_r1,
    const char* tq4_prefill, char* error_message,
    uint64_t error_message_bytes);
uint32_t tq_decode_attention_htp_set_granularity(uint32_t granularity);
// Select the one-graph/one-op TQ4 Encode-and-Append + Attention execution
// plan. This is process-local execution policy; it does not change the frozen
// CURRENT_PACKED allocation ABI. It must be configured before prepare().
uint32_t tq_decode_attention_htp_configure_fused_tq4(
    const char* tq4_r1, const char* tq4_prefill);
uint32_t tq_decode_attention_htp_prepare(
    const TqKvBufferDescriptor* buffer, uint32_t query_heads,
    const uint32_t* row_shapes, uint32_t row_shape_count,
    char* error_message, uint64_t error_message_bytes);
void tq_decode_attention_htp_counters(
    uint64_t* calls, uint64_t* graph_executes, uint64_t* input_copies,
    uint64_t* input_copy_bytes, uint64_t* output_copies,
    uint64_t* output_copy_bytes, uint64_t* kv_output_staging_copies,
    uint64_t* persistent_mem_registrations,
    uint64_t* plane_reregistrations, uint64_t* rejected_calls);
void tq_decode_attention_htp_sessions(uint64_t* sessions_created);
void tq_decode_attention_htp_timings(
    uint64_t* execute_ns, uint64_t* input_copy_ns,
    uint64_t* transform_copy_ns, uint64_t* output_copy_ns,
    uint64_t* total_ns, uint64_t* mem_registration_ns);
// Optional profile output, aggregated across calls.  A normal uninstrumented
// graph returns all zeros.  Instrumented schema v1 is:
// [schema, qtimer_hz, K-load/decode, QK, softmax, V-load/decode, PV,
//  normalize, total] ticks.
void tq_decode_attention_htp_profile(uint64_t profile[9]);
// Per-sequence-length timing/profile buckets are preallocated during prepare;
// querying them performs no graph execution and does not mutate the cache.
uint32_t tq_decode_attention_htp_sequence_bucket_count(void);
uint32_t tq_decode_attention_htp_sequence_bucket(
    uint32_t bucket_index, uint32_t* sequence_length, uint64_t* calls,
    uint64_t* execute_ns, uint64_t* total_ns, uint64_t profile[9]);
void tq_decode_attention_htp_reset_counters(void);
void tq_decode_attention_htp_shutdown(void);

// Layer-fused execution validates both legacy invocations, writes only the
// uncommitted CURRENT_PACKED slots, produces context, and leaves the logical
// sequence commit to the application exactly as the separate calls do.
uint32_t tq_encode_append_attention_htp(
    const TqKvAppendInvocation* append,
    const TqDecodeAttentionInvocation* attention);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TURBOQUANT_CUSTOM_OP_API_H_
