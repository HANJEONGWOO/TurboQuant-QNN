#pragma once

// Tensor-independent views of the existing TQ4 kernels. These functions do not
// allocate or reconstruct a full cache: callers provide the original layer
// planes, and arithmetic is shared with the independently dispatched kernels.
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"

#include <cstdint>

struct TqTq4RawGeometry {
  uint32_t rows;
  uint32_t query_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t max_tokens;
  uint32_t position;
  int32_t query_head_selector;
};

// Complete current-chunk output regions, one contiguous region per KV head.
// Used only by the minimal eight-KV-head integrated decoder graph. A nullptr
// view keeps the original whole-plane in-place append/attention behavior.
struct TqTq4RawCurrent {
  uint8_t* packed_key[8];
  uint8_t* packed_value[8];
  Float16* key_norm[8];
  Float16* value_norm[8];
};

extern "C" uint32_t tqKvEncodeAppendAllHeadTq4Raw(
    QHPI_RuntimeHandle* runtime, const TqTq4RawGeometry* geometry,
    const float* const* transforms, const float* key, const float* value,
    uint8_t* packed_key, uint8_t* packed_value, Float16* key_norm,
    Float16* value_norm, const TqTq4RawCurrent* current = nullptr);

// profile/profile_started retain the original profiling kernel's timer scope.
// Uninstrumented callers pass nullptr/0; instrumented builds require a profile.
extern "C" uint32_t tqDecodeAttentionTq4Raw(
    QHPI_RuntimeHandle* runtime, const TqTq4RawGeometry* geometry,
    const float* const* transforms, const float* query,
    const uint8_t* packed_key, const uint8_t* packed_value,
    const Float16* key_norm, const Float16* value_norm, float* context,
    float* profile, uint64_t profile_started,
    const TqTq4RawCurrent* current = nullptr);
