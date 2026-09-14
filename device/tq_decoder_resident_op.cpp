// Phase-5 HTP decoder glue.  Projection/MLP FullyConnected graphs remain
// QAIRT built-ins; these kernels move every repeated non-linear decoder
// operation to HTP while all tensors stay in one rpcmem workspace.
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// Build-time ablation; no graph signature, transport, or rounding change.
#ifndef TQ_PREFILL_REUSE
#define TQ_PREFILL_REUSE 0
#endif
#ifndef TQ_PREFILL_FAST
#define TQ_PREFILL_FAST 0
#endif

namespace {

uint64_t elements(const QHPI_Tensor* tensor) {
  const QHPI_Shape shape = qhpi_tensor_shape(tensor);
  uint64_t result = 1;
  for (uint32_t index = 0; index < static_cast<uint32_t>(shape.rank); ++index) {
    if (shape.dims[index] <= 0) return 0;
    result *= static_cast<uint64_t>(shape.dims[index]);
  }
  return result;
}

uint32_t rmsnorm_f32_f16(const float* input, const float* weight,
                         float epsilon, uint32_t rows, uint32_t dimension,
                         Float16* output) {
  if (input == nullptr || weight == nullptr || output == nullptr || rows == 0 ||
      dimension == 0 || !std::isfinite(epsilon) || epsilon <= 0.0f) {
    return 1;
  }
  for (uint32_t row = 0; row < rows; ++row) {
    const size_t base = static_cast<size_t>(row) * dimension;
    float sum = 0.0f;
    for (uint32_t channel = 0; channel < dimension; ++channel) {
      const float value = input[base + channel];
      if (!std::isfinite(value) || !std::isfinite(weight[channel])) return 2;
      sum += value * value;
    }
    const float inverse = 1.0f /
                          sqrtf(sum / static_cast<float>(dimension) + epsilon);
    if (!std::isfinite(inverse)) return 2;
    for (uint32_t channel = 0; channel < dimension; ++channel) {
      const float value = input[base + channel] * inverse * weight[channel];
      if (!std::isfinite(value)) return 2;
      output[base + channel] = Float16(value);
    }
  }
  return QHPI_Success;
}

}  // namespace

extern "C" {

uint32_t tqDecoderRmsNormImpl(QHPI_RuntimeHandle*, uint32_t,
                              QHPI_Tensor** outputs, uint32_t,
                              const QHPI_Tensor* const* inputs) {
  const QHPI_Shape shape = qhpi_tensor_shape(inputs[0]);
  if (shape.rank != 4 || shape.dims[0] != 1 || shape.dims[1] != 1) return 1;
  const uint32_t rows = static_cast<uint32_t>(shape.dims[2]);
  const uint32_t dimension = static_cast<uint32_t>(shape.dims[3]);
  if (elements(inputs[1]) != dimension || elements(inputs[2]) != 1 ||
      elements(outputs[0]) != elements(inputs[0])) {
    return 1;
  }
  return rmsnorm_f32_f16(
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0])),
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[1])),
      *static_cast<const float*>(qhpi_tensor_raw_data(inputs[2])), rows,
      dimension, static_cast<Float16*>(qhpi_tensor_raw_data(outputs[0])));
}

uint32_t tqDecoderHeadNormRopeImpl(QHPI_RuntimeHandle*, uint32_t,
                                   QHPI_Tensor** outputs, uint32_t,
                                   const QHPI_Tensor* const* inputs) {
  const QHPI_Shape shape = qhpi_tensor_shape(inputs[0]);
  if (shape.rank != 4 || shape.dims[0] != 1) return 1;
  const uint32_t rows = static_cast<uint32_t>(shape.dims[1]);
  const uint32_t heads = static_cast<uint32_t>(shape.dims[2]);
  const uint32_t dimension = static_cast<uint32_t>(shape.dims[3]);
  if (rows == 0 || heads == 0 || dimension < 2 || (dimension & 1u) != 0 ||
      elements(inputs[1]) != dimension || elements(inputs[2]) != dimension / 2 ||
      elements(inputs[3]) != 1 || elements(inputs[4]) != 1 ||
      elements(outputs[0]) != elements(inputs[0])) {
    return 1;
  }
  const auto* source =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[0]));
  const auto* weight =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[1]));
  const auto* inverse_frequency =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[2]));
  const int32_t position_start =
      *static_cast<const int32_t*>(qhpi_tensor_raw_data(inputs[3]));
  const float epsilon =
      *static_cast<const float*>(qhpi_tensor_raw_data(inputs[4]));
  auto* output = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));
  if (source == nullptr || weight == nullptr || inverse_frequency == nullptr ||
      output == nullptr || position_start < 0 || !std::isfinite(epsilon) ||
      epsilon <= 0.0f) {
    return 1;
  }
  constexpr uint32_t kMaxHeadDimension = 256;
  if (dimension > kMaxHeadDimension) return 1;
  float normalized[kMaxHeadDimension];
  float row_cosine[kMaxHeadDimension / 2];
  float row_sine[kMaxHeadDimension / 2];
  const uint32_t half = dimension / 2;
  for (uint32_t row = 0; row < rows; ++row) {
    const float position = static_cast<float>(position_start + row);
    if (TQ_PREFILL_REUSE && rows > 1) {
      for (uint32_t channel = 0; channel < half; ++channel) {
        const float frequency = inverse_frequency[channel];
        if (!std::isfinite(frequency)) return 2;
        const float angle = position * frequency;
        row_cosine[channel] = cosf(angle);
        row_sine[channel] = sinf(angle);
      }
    }
    for (uint32_t head = 0; head < heads; ++head) {
      const size_t base =
          (static_cast<size_t>(row) * heads + head) * dimension;
      float sum = 0.0f;
      for (uint32_t channel = 0; channel < dimension; ++channel) {
        const float value = static_cast<float>(source[base + channel]);
        if (!std::isfinite(value) || !std::isfinite(weight[channel])) return 2;
        sum += value * value;
      }
      const float inverse = 1.0f /
                            sqrtf(sum / static_cast<float>(dimension) + epsilon);
      if (!std::isfinite(inverse)) return 2;
      for (uint32_t channel = 0; channel < dimension; ++channel) {
        normalized[channel] = static_cast<float>(source[base + channel]) *
                              inverse * weight[channel];
      }
      for (uint32_t channel = 0; channel < half; ++channel) {
        const float frequency = inverse_frequency[channel];
        if (!std::isfinite(frequency)) return 2;
        const float angle = position * frequency;
        const float cosine = TQ_PREFILL_REUSE && rows > 1 ? row_cosine[channel] : cosf(angle);
        const float sine = TQ_PREFILL_REUSE && rows > 1 ? row_sine[channel] : sinf(angle);
        const float first = normalized[channel];
        const float second = normalized[channel + half];
        output[base + channel] = first * cosine - second * sine;
        output[base + channel + half] = second * cosine + first * sine;
      }
    }
  }
  return QHPI_Success;
}

uint32_t tqDecoderCastF16F32Impl(QHPI_RuntimeHandle*, uint32_t,
                                 QHPI_Tensor** outputs, uint32_t,
                                 const QHPI_Tensor* const* inputs) {
  const uint64_t count = elements(inputs[0]);
  if (count == 0 || count != elements(outputs[0])) return 1;
  const auto* input =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[0]));
  auto* output = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));
  if (input == nullptr || output == nullptr) return 1;
  for (uint64_t index = 0; index < count; ++index) {
    output[index] = static_cast<float>(input[index]);
    if (!std::isfinite(output[index])) return 2;
  }
  return QHPI_Success;
}

uint32_t tqDecoderCastF32F16Impl(QHPI_RuntimeHandle*, uint32_t,
                                 QHPI_Tensor** outputs, uint32_t,
                                 const QHPI_Tensor* const* inputs) {
  const uint64_t count = elements(inputs[0]);
  if (count == 0 || count != elements(outputs[0])) return 1;
  const auto* input =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  auto* output = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[0]));
  if (input == nullptr || output == nullptr) return 1;
  for (uint64_t index = 0; index < count; ++index) {
    if (!std::isfinite(input[index])) return 2;
    output[index] = Float16(input[index]);
  }
  return QHPI_Success;
}

uint32_t tqDecoderResidualRmsNormImpl(QHPI_RuntimeHandle*, uint32_t,
                                      QHPI_Tensor** outputs, uint32_t,
                                      const QHPI_Tensor* const* inputs) {
  const QHPI_Shape shape = qhpi_tensor_shape(inputs[0]);
  if (shape.rank != 4 || shape.dims[0] != 1 || shape.dims[1] != 1) return 1;
  const uint32_t rows = static_cast<uint32_t>(shape.dims[2]);
  const uint32_t dimension = static_cast<uint32_t>(shape.dims[3]);
  const uint64_t count = elements(inputs[0]);
  if (count == 0 || elements(inputs[1]) != count ||
      elements(inputs[2]) != dimension || elements(inputs[3]) != 1 ||
      elements(outputs[0]) != count || elements(outputs[1]) != count) {
    return 1;
  }
  const auto* hidden =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const auto* branch =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[1]));
  const auto* weight =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[2]));
  const float epsilon =
      *static_cast<const float*>(qhpi_tensor_raw_data(inputs[3]));
  auto* residual = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));
  auto* normalized =
      static_cast<Float16*>(qhpi_tensor_raw_data(outputs[1]));
  if (hidden == nullptr || branch == nullptr || residual == nullptr ||
      normalized == nullptr) {
    return 1;
  }
  if (TQ_PREFILL_FAST && rows > 1) {
    // Consume each freshly computed residual in the sum immediately.  This
    // removes a complete DDR read of the residual tensor while preserving the
    // exact channel-ascending scalar sum and the two output tensor values.
    // Each row is independent; this does not require QHPI self-slicing, a new
    // graph signature, persistent scratch, or a different rounding order.
    if (weight == nullptr || dimension == 0 || !std::isfinite(epsilon) ||
        epsilon <= 0.0f) {
      return 1;
    }
    for (uint32_t channel = 0; channel < dimension; ++channel) {
      if (!std::isfinite(weight[channel])) return 2;
    }
    for (uint32_t row = 0; row < rows; ++row) {
      const size_t base = static_cast<size_t>(row) * dimension;
      float sum = 0.0f;
      for (uint32_t channel = 0; channel < dimension; ++channel) {
        const float value = hidden[base + channel] +
                            static_cast<float>(branch[base + channel]);
        if (!std::isfinite(value)) return 2;
        residual[base + channel] = value;
        sum += value * value;
      }
      const float inverse =
          1.0f / sqrtf(sum / static_cast<float>(dimension) + epsilon);
      if (!std::isfinite(inverse)) return 2;
      for (uint32_t channel = 0; channel < dimension; ++channel) {
        const float value = residual[base + channel] * inverse * weight[channel];
        if (!std::isfinite(value)) return 2;
        normalized[base + channel] = Float16(value);
      }
    }
    return QHPI_Success;
  }
  for (uint64_t index = 0; index < count; ++index) {
    residual[index] = hidden[index] + static_cast<float>(branch[index]);
    if (!std::isfinite(residual[index])) return 2;
  }
  return rmsnorm_f32_f16(residual, weight, epsilon, rows, dimension,
                         normalized);
}

uint32_t tqDecoderSiluMultiplyImpl(QHPI_RuntimeHandle*, uint32_t,
                                   QHPI_Tensor** outputs, uint32_t,
                                   const QHPI_Tensor* const* inputs) {
  const uint64_t count = elements(inputs[0]);
  if (count == 0 || elements(inputs[1]) != count ||
      elements(outputs[0]) != count) {
    return 1;
  }
  const auto* gate =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[0]));
  const auto* up =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[1]));
  auto* output = static_cast<Float16*>(qhpi_tensor_raw_data(outputs[0]));
  if (gate == nullptr || up == nullptr || output == nullptr) return 1;
  // Memoize the EXACT FP32 scalar result by FP16 input bits, not an
  // approximate activation LUT. Private to this invocation (thread safe).
  // M=1 stays scalar; large prefill reuses repeated FP16 values. Bounded DSP
  // scratch: 256 KiB values + 8 KiB validity, independent of sequence length.
  // FAST uses the impossible finite-result bits 0xffffffff as an empty entry,
  // so a hit needs one load instead of a bitmap load plus a value load.  Bits
  // are inspected with memcpy (no type-punning or floating NaN comparisons).
  // Invalid inputs still fail closed before a memo entry can be reused.
  struct Memo {
    float* values = nullptr;
    uint8_t* valid = nullptr;
    ~Memo() { std::free(values); }
  } memo;
  if ((TQ_PREFILL_REUSE || TQ_PREFILL_FAST) && count >= 65536) {
    const size_t values_bytes = 65536 * sizeof(float);
    memo.values = static_cast<float*>(
        std::malloc(values_bytes + (TQ_PREFILL_FAST ? 0 : 8192)));
    if (memo.values == nullptr) return 3;  // fail closed, no silent fallback
    if (TQ_PREFILL_FAST) {
      static_assert(sizeof(float) == sizeof(uint32_t), "FP32 storage required");
      std::memset(memo.values, 0xff, values_bytes);
    } else {
      memo.valid = reinterpret_cast<uint8_t*>(memo.values + 65536);
      std::memset(memo.valid, 0, 8192);
    }
  }
  for (uint64_t index = 0; index < count; ++index) {
    float silu;
    if (memo.values != nullptr) {
      static_assert(sizeof(Float16) == sizeof(uint16_t), "FP16 storage required");
      uint16_t bits;
      std::memcpy(&bits, gate + index, sizeof(bits));
      if (TQ_PREFILL_FAST) {
        uint32_t cached_bits;
        std::memcpy(&cached_bits, memo.values + bits, sizeof(cached_bits));
        if (cached_bits == UINT32_MAX) {
          const float value = static_cast<float>(gate[index]);
          silu = value / (1.0f + expf(-value));
          if (!std::isfinite(silu)) return 2;
          memo.values[bits] = silu;
        } else {
          std::memcpy(&silu, &cached_bits, sizeof(silu));
        }
      } else {
        const uint32_t byte = bits >> 3;
        const uint8_t mask = static_cast<uint8_t>(1u << (bits & 7u));
        if ((memo.valid[byte] & mask) == 0) {
          const float value = static_cast<float>(gate[index]);
          memo.values[bits] = value / (1.0f + expf(-value));
          memo.valid[byte] |= mask;
        }
        silu = memo.values[bits];
      }
    } else {
      const float value = static_cast<float>(gate[index]);
      silu = value / (1.0f + expf(-value));
    }
    const float product = silu * static_cast<float>(up[index]);
    if (!std::isfinite(product)) return 2;
    output[index] = Float16(product);
  }
  return QHPI_Success;
}

uint32_t tqDecoderResidualImpl(QHPI_RuntimeHandle*, uint32_t,
                               QHPI_Tensor** outputs, uint32_t,
                               const QHPI_Tensor* const* inputs) {
  const uint64_t count = elements(inputs[0]);
  if (count == 0 || elements(inputs[1]) != count ||
      elements(outputs[0]) != count) {
    return 1;
  }
  const auto* hidden =
      static_cast<const float*>(qhpi_tensor_raw_data(inputs[0]));
  const auto* branch =
      static_cast<const Float16*>(qhpi_tensor_raw_data(inputs[1]));
  auto* output = static_cast<float*>(qhpi_tensor_raw_data(outputs[0]));
  if (hidden == nullptr || branch == nullptr || output == nullptr) return 1;
  for (uint64_t index = 0; index < count; ++index) {
    output[index] = hidden[index] + static_cast<float>(branch[index]);
    if (!std::isfinite(output[index])) return 2;
  }
  return QHPI_Success;
}

}  // extern "C"

#define TQ_SIG(type) \
  {type, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}

static QHPI_Tensor_Signature_v1 rms_in[] = {
    TQ_SIG(QHPI_Float32), TQ_SIG(QHPI_Float32), TQ_SIG(QHPI_Float32)};
static QHPI_Tensor_Signature_v1 rms_out[] = {TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 rope_in[] = {
    TQ_SIG(QHPI_Float16), TQ_SIG(QHPI_Float32), TQ_SIG(QHPI_Float32),
    TQ_SIG(QHPI_Int32), TQ_SIG(QHPI_Float32)};
static QHPI_Tensor_Signature_v1 rope_out[] = {TQ_SIG(QHPI_Float32)};
static QHPI_Tensor_Signature_v1 cast_f16_in[] = {TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 cast_f32_out[] = {TQ_SIG(QHPI_Float32)};
static QHPI_Tensor_Signature_v1 cast_f32_in[] = {TQ_SIG(QHPI_Float32)};
static QHPI_Tensor_Signature_v1 cast_f16_out[] = {TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 residual_rms_in[] = {
    TQ_SIG(QHPI_Float32), TQ_SIG(QHPI_Float16), TQ_SIG(QHPI_Float32),
    TQ_SIG(QHPI_Float32)};
static QHPI_Tensor_Signature_v1 residual_rms_out[] = {
    TQ_SIG(QHPI_Float32), TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 silu_in[] = {
    TQ_SIG(QHPI_Float16), TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 silu_out[] = {TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 residual_in[] = {
    TQ_SIG(QHPI_Float32), TQ_SIG(QHPI_Float16)};
static QHPI_Tensor_Signature_v1 residual_out[] = {TQ_SIG(QHPI_Float32)};

#define TQ_KERNEL(fn, inputs, outputs)                                      \
  {.function_name = THIS_PKG_NAME_STR "::" #fn,                           \
   .function = fn,                                                         \
   .resources = QHPI_RESOURCE_HVX,                                         \
   .source_destructive = false,                                            \
   .multithreaded = false,                                                 \
   .variable_inputs = false,                                               \
   .variable_outputs = false,                                              \
   .min_inputs = static_cast<uint32_t>(sizeof(inputs) / sizeof(inputs[0])), \
   .input_signature = inputs,                                              \
   .min_outputs =                                                          \
       static_cast<uint32_t>(sizeof(outputs) / sizeof(outputs[0])),         \
   .output_signature = outputs,                                            \
   .cost_function = nullptr,                                               \
   .sync_block_size = 0,                                                   \
   .precomputed_data_size = 0,                                             \
   .do_precomputation_function = nullptr,                                  \
   .function_with_precomputed_data = nullptr}

static QHPI_Kernel_v1 rms_kernels[] = {
    TQ_KERNEL(tqDecoderRmsNormImpl, rms_in, rms_out)};
static QHPI_Kernel_v1 rope_kernels[] = {
    TQ_KERNEL(tqDecoderHeadNormRopeImpl, rope_in, rope_out)};
static QHPI_Kernel_v1 cast_f16_f32_kernels[] = {
    TQ_KERNEL(tqDecoderCastF16F32Impl, cast_f16_in, cast_f32_out)};
static QHPI_Kernel_v1 cast_f32_f16_kernels[] = {
    TQ_KERNEL(tqDecoderCastF32F16Impl, cast_f32_in, cast_f16_out)};
static QHPI_Kernel_v1 residual_rms_kernels[] = {
    TQ_KERNEL(tqDecoderResidualRmsNormImpl, residual_rms_in, residual_rms_out)};
static QHPI_Kernel_v1 silu_kernels[] = {
    TQ_KERNEL(tqDecoderSiluMultiplyImpl, silu_in, silu_out)};
static QHPI_Kernel_v1 residual_kernels[] = {
    TQ_KERNEL(tqDecoderResidualImpl, residual_in, residual_out)};

static QHPI_OpInfo_v1 decoder_ops[] = {
    {.name = THIS_PKG_NAME_STR "::TqDecoderRmsNorm",
     .num_kernels = 1, .kernels = rms_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecoderHeadNormRope",
     .num_kernels = 1, .kernels = rope_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecoderCastF16F32",
     .num_kernels = 1, .kernels = cast_f16_f32_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecoderCastF32F16",
     .num_kernels = 1, .kernels = cast_f32_f16_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecoderResidualRmsNorm",
     .num_kernels = 1, .kernels = residual_rms_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecoderSiluMultiply",
     .num_kernels = 1, .kernels = silu_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
    {.name = THIS_PKG_NAME_STR "::TqDecoderResidual",
     .num_kernels = 1, .kernels = residual_kernels,
     .early_rewrite = nullptr, .shape_required = nullptr,
     .shape_legalized = nullptr, .tile_output = 0, .build_tile = nullptr,
     .late_rewrite = nullptr, .Reserved_1 = nullptr, .Reserved_2 = nullptr,
     .Reserved_3 = nullptr, .Reserved_4 = nullptr},
};

void register_tq_decoder_resident_ops() {
  qhpi_register_ops_v1(
      static_cast<uint32_t>(sizeof(decoder_ops) / sizeof(decoder_ops[0])),
      decoder_ops, THIS_PKG_NAME_STR);
}
