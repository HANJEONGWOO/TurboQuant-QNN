#include <hexagon_standalone.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kFloatLanes = 32;

HVX_Vector splat(float value) {
  union {
    float f;
    int32_t i;
  } bits{value};
  return Q6_V_vsplat_R(bits.i);
}

float dot_hvx(const float* left, const float* right, int count) {
  HVX_Vector accumulator = Q6_V_vzero();
  const HVX_Vector zero = Q6_V_vzero();
  for (int index = 0; index < count; index += kFloatLanes) {
    const HVX_Vector l = *reinterpret_cast<const HVX_Vector*>(left + index);
    const HVX_Vector r = *reinterpret_cast<const HVX_Vector*>(right + index);
    accumulator = Q6_Vqf32_vadd_Vqf32Vqf32(
        accumulator, Q6_Vqf32_vmpy_VsfVsf(l, r));
  }
  for (int shift = 64; shift >= 4; shift >>= 1) {
    const HVX_Vector ieee = Q6_Vsf_equals_Vqf32(accumulator);
    accumulator = Q6_Vqf32_vadd_Vqf32Vsf(
        accumulator, Q6_V_vlalign_VVR(ieee, zero, shift));
  }
  alignas(128) float reduced[kFloatLanes];
  *reinterpret_cast<HVX_Vector*>(reduced) =
      Q6_Vsf_equals_Vqf32(accumulator);
  return reduced[kFloatLanes - 1];
}

}  // namespace

int main() {
  alignas(128) __fp16 half_values[64];
  alignas(128) float converted[64];
  for (int index = 0; index < 64; ++index) {
    half_values[index] = static_cast<float>(index) + 0.5f;
  }
  const HVX_Vector packed =
      *reinterpret_cast<const HVX_Vector*>(half_values);
  const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(packed);
  const HVX_VectorPair ordered =
      Q6_W_vshuff_VVR(Q6_V_hi_W(pair), Q6_V_lo_W(pair), -4);
  *reinterpret_cast<HVX_Vector*>(converted) = Q6_V_lo_W(ordered);
  *reinterpret_cast<HVX_Vector*>(converted + 32) = Q6_V_hi_W(ordered);
  int conversion_mismatches = 0;
  for (int index = 0; index < 64; ++index) {
    if (converted[index] != static_cast<float>(half_values[index])) {
      if (conversion_mismatches < 8) {
        std::printf("CONVERT index=%d got=%g expected=%g\n", index,
                    converted[index], static_cast<float>(half_values[index]));
      }
      ++conversion_mismatches;
    }
  }

  alignas(128) float left[128];
  alignas(128) float right[128];
  for (int index = 0; index < 128; ++index) {
    left[index] = static_cast<float>(index - 63) / 97.0f;
    right[index] = static_cast<float>((index * 7) % 31 - 15) / 37.0f;
  }
  float scalar_dot = 0.0f;
  for (int index = 0; index < 128; ++index) {
    scalar_dot += left[index] * right[index];
  }
  const float vector_dot = dot_hvx(left, right, 128);
  const float dot_relative =
      std::fabs(vector_dot - scalar_dot) / std::fmax(std::fabs(scalar_dot), 1e-20f);

  alignas(128) float accumulator[128];
  alignas(128) float value[128];
  alignas(128) float expected[128];
  constexpr float previous = 0.625f;
  constexpr float current = 0.375f;
  for (int index = 0; index < 128; ++index) {
    accumulator[index] = left[index];
    value[index] = right[index];
    expected[index] = accumulator[index] * previous + value[index] * current;
  }
  const HVX_Vector previous_vector = splat(previous);
  const HVX_Vector current_vector = splat(current);
  for (int index = 0; index < 128; index += 32) {
    const HVX_Vector old_value =
        *reinterpret_cast<const HVX_Vector*>(accumulator + index);
    const HVX_Vector new_value =
        *reinterpret_cast<const HVX_Vector*>(value + index);
    const HVX_Vector sum = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(old_value, previous_vector),
        Q6_Vqf32_vmpy_VsfVsf(new_value, current_vector));
    *reinterpret_cast<HVX_Vector*>(accumulator + index) =
        Q6_Vsf_equals_Vqf32(sum);
  }
  float pv_max_abs = 0.0f;
  for (int index = 0; index < 128; ++index) {
    pv_max_abs =
        std::fmax(pv_max_abs, std::fabs(accumulator[index] - expected[index]));
  }

  std::printf(
      "HVX_MATH conversion_mismatches=%d scalar_dot=%g vector_dot=%g "
      "dot_relative=%g pv_max_abs=%g\n",
      conversion_mismatches, scalar_dot, vector_dot, dot_relative, pv_max_abs);
  return conversion_mismatches == 0 && dot_relative < 2.0e-5f &&
                 pv_max_abs < 2.0e-6f
             ? 0
             : 1;
}
