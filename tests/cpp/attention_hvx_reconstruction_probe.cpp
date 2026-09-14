// Compile the real kernel in the same translation unit so this exercises the
// shipped reconstruction functions, not a second implementation of HVX math.
#include "tq_decode_attention_fused_op.cpp"

#include <cstdio>
#include <cstring>

int main() {
  uint32_t state = 314159;
  uint32_t compared = 0;
  uint32_t mismatches = 0;
  float codebook[16];
  for (unsigned i = 0; i < 16; ++i) codebook[i] = (static_cast<float>(i) - 7.5f) / 9.1f;
  codebook[0] = -0.f;
  codebook[15] = 1.e-38f;
  const TqReconstructionCodebook lookup = tq_reconstruction_codebook(codebook);
  for (uint32_t dimension = 2; dimension <= 256; dimension *= 2) {
    for (uint32_t trial = 0; trial < 256; ++trial) {
      alignas(128) float scalar[256];
      alignas(128) float vector[256];
      alignas(128) float signs[256];
      uint8_t packed[128];
      for (uint32_t i = 0; i < dimension; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        const int32_t numerator = static_cast<int32_t>(state % 65537) - 32768;
        scalar[i] = static_cast<float>(numerator) / 371.f;
        if (trial == 0) scalar[i] = i & 1 ? -0.f : 0.f;
        if (trial == 1) scalar[i] = i & 1 ? -1.e-38f : 1.e-38f;
        vector[i] = scalar[i];
        signs[i] = state & 256 ? -1.f : 1.f;
        if (i % 2 == 0) packed[i / 2] = static_cast<uint8_t>((i * 13 + trial) % 256);
      }
      if (trial > 1) {
        tq_unpack_signed(packed, lookup, signs, dimension, vector);
        for (uint32_t i = 0; i < dimension; ++i) {
          const uint8_t index = (i & 1) == 0 ? packed[i / 2] & 15 : packed[i / 2] >> 4;
          scalar[i] = codebook[index] * signs[i];
          ++compared;
          if (std::memcmp(scalar + i, vector + i, sizeof(float)) != 0) {
            if (mismatches < 8) std::printf("LUT dim=%u trial=%u i=%u scalar=%a vector=%a\n",
                                          static_cast<unsigned>(dimension), static_cast<unsigned>(trial),
                                          static_cast<unsigned>(i), scalar[i], vector[i]);
            ++mismatches;
          }
        }
      }
      tq_fwht_scalar(scalar, dimension);
      tq_fwht(vector, dimension);
      for (uint32_t i = 0; i < dimension; ++i) {
        ++compared;
        if (std::memcmp(scalar + i, vector + i, sizeof(float)) != 0) {
          if (mismatches < 8) std::printf("FWHT dim=%u trial=%u i=%u scalar=%a vector=%a\n",
                                        static_cast<unsigned>(dimension), static_cast<unsigned>(trial),
                                        static_cast<unsigned>(i), scalar[i], vector[i]);
          ++mismatches;
        }
      }
      const float norm = trial == 0 ? 0.f : static_cast<float>(trial) / 997.f;
      for (uint32_t i = 0; i < dimension; ++i) scalar[i] *= signs[i] * norm;
      tq_reconstruction_scale(vector, signs, norm, dimension);
      for (uint32_t i = 0; i < dimension; ++i) {
        ++compared;
        if (std::memcmp(scalar + i, vector + i, sizeof(float)) != 0) {
          if (mismatches < 8) std::printf("SCALE dim=%u trial=%u i=%u scalar=%a vector=%a\n",
                                        static_cast<unsigned>(dimension), static_cast<unsigned>(trial),
                                        static_cast<unsigned>(i), scalar[i], vector[i]);
          ++mismatches;
        }
      }
    }
  }
  std::printf("HVX_RECON compared=%u mismatches=%u\n", static_cast<unsigned>(compared),
              static_cast<unsigned>(mismatches));
  return mismatches == 0 ? 0 : 1;
}
