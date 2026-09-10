#ifndef TQ_KV_APPEND_SLOTS_API_H_
#define TQ_KV_APPEND_SLOTS_API_H_

#include "turboquant_custom_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Call after prepare_layer has prepared every scheduled row shape. Register
// exactly the explicit (rows, position) schedule for every layer, with 16 FP16
// or 32 TQ4 fully written current-chunk/head outputs per invocation. No complete
// cache plane is an output, and no output aliases are assumed. Handles stay
// alive until adapter shutdown. The caller must retain the original allocation.
//
// The schedule must be ordered, contiguous, begin at zero, and fit capacity.
// At most 65,536 output handles may be live in one allocation's schedule.
// This permits chunk128 PPL and bounded M=1 decode without preregistering every
// possible capacity/row combination. Unprepared invocations fail closed; there
// is no transient-registration or CPU fallback. Repeating the exact prepare is
// idempotent. Failed prepare releases all newly registered output handles and
// performs no KV writes. Existing prepared schedules cannot be replaced.
uint32_t tq_kv_append_htp_prepare_layer_slots(
    const TqKvBufferDescriptor* buffer, const uint32_t* row_shapes,
    const uint32_t* positions, uint32_t schedule_count,
    char* error_message, uint64_t error_message_bytes);

// Explicit larger schedule budget (up to 262144); legacy API retains 65536.
uint32_t tq_kv_append_htp_prepare_layer_slots_budgeted(
    const TqKvBufferDescriptor* buffer, const uint32_t* row_shapes,
    const uint32_t* positions, uint32_t schedule_count, uint64_t handle_budget,
    char* error_message, uint64_t error_message_bytes);

#ifdef __cplusplus
}
#endif
#endif
