// Process-local adapter for one precompiled QNN graph per decoder layer.
#ifndef TQ_DECODER_LAYER_API_H_
#define TQ_DECODER_LAYER_API_H_

#include "tq_decoder_resident_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TqDecoderLayerCounters {
  uint64_t sessions_created;
  uint64_t contexts_loaded;
  uint64_t graph_executes;
  uint64_t graph_execute_ns;
  uint64_t persistent_mem_registrations;
  uint64_t mem_registration_ns;
  uint64_t invocation_mem_registrations;
  uint64_t host_intermediate_copies;
  uint64_t rejected_calls;
  // Rolling M=1 current-output slots only. Live/peak are gauges; all other
  // values are cumulative. Prepare-time first slots are included, and execute-
  // time registrations additionally increment invocation_mem_registrations.
  uint64_t slot_live_handles;
  uint64_t slot_peak_handles;
  uint64_t slot_registrations;
  uint64_t slot_deregistrations;
  uint64_t slot_registration_ns;
  uint64_t slot_deregistration_ns;
} TqDecoderLayerCounters;

// Borrow the append-owned runtime. The caller must shut this adapter down
// before releasing that runtime or its workspace/KV allocations. No lease is
// transferred, and this adapter never creates/frees a backend or device.
uint32_t tq_decoder_layer_htp_configure_shared(
    const void* qnn_provider, void* backend_handle, void* device_handle,
    const char* system_library, char* error_message,
    uint64_t error_message_bytes);

// Select the split graph-name namespace after configure and before prepare.
// Default is fused (legacy graph names). Wrong variant artifacts fail closed.
uint32_t tq_decoder_layer_htp_set_split(uint32_t split);

// Bind four complete per-layer past KV planes, and preregister every fixed-row
// current output slot directly in the original CURRENT_PACKED allocation.
// Opt-in rolling registration retains only one M=1 current slot per layer;
// prefill row shapes retain eager registration. No graph/layout ABI changes.
// Each head output is fully written; no graph in-place alias is required.
// FP32 hidden ping-pong regions are registered once. Context files are
// decoder_layers_sNNN_rR.SM8850.bin, with four consecutive layer graphs
// per context shard. Identical IO bindings are shared within a shard. Even layers
// read hidden_a/write hidden_b; odd layers do the reverse, so an even layer
// count leaves the final hidden state in hidden_a. Prepare may load a prefix
// of layers for a layer-0 correctness diagnostic.
uint32_t tq_decoder_layer_htp_prepare(
    const char* context_directory, uint32_t layers, uint32_t rows,
    const TqDecoderWorkspaceDescriptor* workspace,
    const TqKvBufferDescriptor* kv, char* error_message,
    uint64_t error_message_bytes);

// Additive bounded schedule API. Different row shapes share one KV allocation;
// switching shapes is permitted only after a complete layer sweep.
uint32_t tq_decoder_layer_htp_prepare_positions(
    const char* context_directory, uint32_t layers, uint32_t rows,
    uint32_t first_position, uint32_t slot_count,
    const TqDecoderWorkspaceDescriptor* workspace,
    const TqKvBufferDescriptor* kv, char* error_message,
    uint64_t error_message_bytes);

// Only position/sequence_length are written by this adapter. Position must
// equal sequence_metadata[layer].committed_tokens; an already committed slot
// is never overwritten. Exactly one execute is submitted on a valid call.
// Position must be aligned to the prepared row count. Every output memhandle
// is selected from prepare-time registrations by default. In opt-in rolling
// M=1 mode, changing position releases the previous slot and registers the new
// slot before graphExecute. Registration failure cannot execute or commit.
// The caller owns logical KV commit, and must not commit or
// consume outputs after failure. Uncommitted KV slots may be partially written.
uint32_t tq_decoder_layer_htp_execute(
    uint32_t rows, uint32_t layer, uint32_t position,
    uint32_t sequence_length, char* error_message,
    uint64_t error_message_bytes);

// Return a borrowed view of an exposed output from the selected layer. Debug
// contexts expose additional intermediate outputs; querying an absent output
// fails rather than returning stale workspace contents. Valid after execute.
uint32_t tq_decoder_layer_htp_output(
    uint32_t layer, const char* name, TqDecoderResidentTensor* tensor,
    char* error_message, uint64_t error_message_bytes);

void tq_decoder_layer_htp_counters(TqDecoderLayerCounters* counters);
void tq_decoder_layer_htp_reset_counters(void);
void tq_decoder_layer_htp_shutdown(void);

#ifdef __cplusplus
}
#endif
#endif  // TQ_DECODER_LAYER_API_H_
