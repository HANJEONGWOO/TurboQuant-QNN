// Copyright (c) 2026.
//
// Process-local Phase-5 ABI for the HTP-resident decoder workspace.  This is
// deliberately separate from the persistent CURRENT_PACKED KV ABI: no QNN
// handle is stored in either descriptor and every pointer is valid only for
// the lifetime of the configured adapter in the current process.

#ifndef TQ_DECODER_RESIDENT_API_H_
#define TQ_DECODER_RESIDENT_API_H_

#include <stdint.h>

#include "turboquant_custom_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TQ_DECODER_RESIDENT_API_VERSION UINT32_C(1)
#define TQ_DECODER_WORKSPACE_DESCRIPTOR_V1_BYTES UINT32_C(1192)

enum {
  TQ_DECODER_TENSOR_FLOAT16 = 1,
  TQ_DECODER_TENSOR_FLOAT32 = 2,
};

// A tensor occupies one region of the single application-visible rpcmem
// workspace.  data is redundant with allocation_base + offset and is present
// only to make the native runner integration explicit and auditable.
typedef struct TqDecoderResidentTensor {
  uint64_t offset;
  uint64_t bytes;
  uint64_t element_count;
  uint32_t data_type;
  uint32_t rank;
  uint32_t dimensions[4];
  uint8_t* data;
} TqDecoderResidentTensor;

typedef struct TqDecoderWorkspaceDescriptor {
  uint32_t struct_version;
  uint32_t struct_bytes;
  uint64_t allocation_identity;
  uint8_t* allocation_base;
  uint64_t allocation_bytes;
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t intermediate_size;
  uint32_t query_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t vocab_size;
  uint32_t reserved0;

  // hidden_a is the layer-entry/layer-exit state.  hidden_b is the temporary
  // post-attention residual.  Both are in the same rpcmem allocation.
  TqDecoderResidentTensor hidden_a;
  TqDecoderResidentTensor hidden_b;
  TqDecoderResidentTensor attention_norm;
  TqDecoderResidentTensor q_projection;
  TqDecoderResidentTensor k_projection;
  TqDecoderResidentTensor v_projection;
  TqDecoderResidentTensor query;
  TqDecoderResidentTensor key;
  TqDecoderResidentTensor value;
  TqDecoderResidentTensor attention_context;
  TqDecoderResidentTensor attention_context_fp16;
  TqDecoderResidentTensor attention_branch;
  TqDecoderResidentTensor mlp_norm;
  TqDecoderResidentTensor gate;
  TqDecoderResidentTensor up;
  TqDecoderResidentTensor gated;
  TqDecoderResidentTensor down;
  TqDecoderResidentTensor final_norm;
  TqDecoderResidentTensor logits;
  uint64_t reserved[8];
} TqDecoderWorkspaceDescriptor;

typedef struct TqDecoderLayerWeights {
  TqConstTensorF32 input_norm;
  TqConstTensorF32 post_attention_norm;
  TqConstTensorF32 query_head_norm;
  TqConstTensorF32 key_head_norm;
} TqDecoderLayerWeights;

typedef struct TqDecoderResidentCounters {
  uint64_t sessions_created;
  uint64_t workspaces_created;
  uint64_t graph_executes;
  uint64_t persistent_mem_registrations;
  uint64_t invocation_mem_registrations;
  uint64_t host_hidden_loads;
  uint64_t host_hidden_load_bytes;
  uint64_t host_intermediate_copies;
  uint64_t cpu_elementwise_fallbacks;
  uint64_t rejected_calls;
} TqDecoderResidentCounters;

// Configure on the already prepared append-owned custom-op runtime.  The
// caller transfers one append-runtime lease to this adapter on success.
uint32_t tq_decoder_resident_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    void* append_runtime_lease, const char* model_r1,
    const char* model_prefill, char* error_message,
    uint64_t error_message_bytes);

// Copies immutable norm weights once into rpcmem, composes/finalizes every
// requested fixed-row graph, allocates one workspace per row shape, and
// persistently registers every workspace/constant region before inference.
uint32_t tq_decoder_resident_htp_prepare(
    uint32_t layers, uint32_t hidden_size, uint32_t intermediate_size,
    uint32_t query_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t vocab_size, float rms_epsilon, float rope_theta,
    const TqDecoderLayerWeights* layer_weights,
    TqConstTensorF32 final_norm, const uint32_t* row_shapes,
    uint32_t row_shape_count, char* error_message,
    uint64_t error_message_bytes);

uint32_t tq_decoder_resident_htp_workspace(
    uint32_t rows, TqDecoderWorkspaceDescriptor* workspace,
    char* error_message, uint64_t error_message_bytes);

// The only normal decoder-loop host write: seed the resident hidden state from
// the embedding lookup performed by the application.
uint32_t tq_decoder_resident_htp_load_hidden(
    uint32_t rows, const float* hidden, uint64_t element_count,
    char* error_message, uint64_t error_message_bytes);

uint32_t tq_decoder_resident_htp_attention_norm(
    uint32_t rows, uint32_t layer, char* error_message,
    uint64_t error_message_bytes);
uint32_t tq_decoder_resident_htp_qkv_postprocess(
    uint32_t rows, uint32_t layer, uint32_t position,
    char* error_message, uint64_t error_message_bytes);
uint32_t tq_decoder_resident_htp_context_to_fp16(
    uint32_t rows, char* error_message, uint64_t error_message_bytes);
uint32_t tq_decoder_resident_htp_attention_residual_norm(
    uint32_t rows, uint32_t layer, char* error_message,
    uint64_t error_message_bytes);
uint32_t tq_decoder_resident_htp_silu_multiply(
    uint32_t rows, char* error_message, uint64_t error_message_bytes);
uint32_t tq_decoder_resident_htp_mlp_residual(
    uint32_t rows, char* error_message, uint64_t error_message_bytes);
uint32_t tq_decoder_resident_htp_final_norm(
    uint32_t rows, char* error_message, uint64_t error_message_bytes);

void tq_decoder_resident_htp_counters(TqDecoderResidentCounters* counters);
// Cumulative host wall time spent inside glue graphExecute calls, including
// final RMSNorm. Kept outside the frozen counters struct; reset_counters also
// resets this measurement. This is not a DSP-only kernel timer.
void tq_decoder_resident_htp_timings(uint64_t* graph_execute_ns);
void tq_decoder_resident_htp_reset_counters(void);
void tq_decoder_resident_htp_shutdown(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TQ_DECODER_RESIDENT_API_H_
