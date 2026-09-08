#pragma once

#include "turboquant_custom_op_api.h"

// Private adapter preparation extension, not the public custom-op ABI. Normal
// attention prepare must create each requested row graph first. Register all
// planned current slots before execution; invocation never registers/copies KV.
// Duplicate schedule entries are idempotent. At most 65536 slot handles/session.
extern "C" uint32_t tq_encode_append_attention_htp_prepare_slots(
    const TqKvBufferDescriptor* buffer, const uint32_t* rows,
    const uint32_t* positions, uint32_t count, char* error,
    uint64_t error_bytes);
