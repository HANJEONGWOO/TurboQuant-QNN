#pragma once

// Package-only diagnostics. This never adds tensors or changes QHPI kernel
// metadata, scheduling, cache ownership, or the existing raw helper ABI.
#ifndef TQ_KERNEL_DIAGNOSTIC
#define TQ_KERNEL_DIAGNOSTIC 0
#endif
#if TQ_KERNEL_DIAGNOSTIC != 0 && TQ_KERNEL_DIAGNOSTIC != 1
#error "TQ_KERNEL_DIAGNOSTIC must be 0 or 1"
#endif
#if TQ_KERNEL_DIAGNOSTIC && TQ_ATTN_PROFILE
#error "side-channel diagnostics cannot use the legacy profile-output ABI"
#endif
#if TQ_KERNEL_DIAGNOSTIC && \
    (defined(__hexagon__) || defined(TQ_KERNEL_DIAGNOSTIC_HOST_TEST))
#define TQ_KERNEL_DIAGNOSTIC_ACTIVE 1
#else
#define TQ_KERNEL_DIAGNOSTIC_ACTIVE 0
#endif

#if TQ_KERNEL_DIAGNOSTIC_ACTIVE
#include "tq_tq4_raw_kernels.h"
#include <cstdint>
#include <limits>
#if defined(__hexagon__)
#include "HAP_perf.h"
#include "HAP_farf.h"
#else
// Explicit host shim only; a production ARM provider never fabricates timing.
#include <cstdio>
extern "C" uint64_t tq_kernel_diagnostic_test_ticks();
#endif

struct TqKernelDiagnostic {
  enum Stage : uint32_t { kKey, kQk, kSoftmax, kValue, kPv, kNormalize, kStages };
  uint64_t start = 0, encode_start = 0, encode_end = 0;
  uint64_t attention_start = 0, end = 0;
  uint64_t stage[kStages] = {};
  uint64_t token_visits = 0, normalizations = 0, timer_reads = 0;
};

inline uint64_t tq_kernel_diagnostic_clock() {
  // Keep materialized score/accumulator accesses on the intended side of the
  // timer. This diagnostic-only compiler barrier is not an inter-slice barrier.
  __asm__ __volatile__("" ::: "memory");
#if defined(__hexagon__)
  const auto value = static_cast<uint64_t>(HAP_perf_get_qtimer_count());
#else
  const auto value = tq_kernel_diagnostic_test_ticks();
#endif
  __asm__ __volatile__("" ::: "memory");
  return value;
}

inline uint64_t tq_kernel_diagnostic_tick(TqKernelDiagnostic* record) {
  if (record == nullptr) return 0;
  ++record->timer_reads;
  return tq_kernel_diagnostic_clock();
}

inline void tq_kernel_diagnostic_add(TqKernelDiagnostic* record,
                                     TqKernelDiagnostic::Stage stage,
                                     uint64_t started) {
  if (record != nullptr)
    record->stage[stage] += tq_kernel_diagnostic_tick(record) - started;
}

inline void tq_kernel_diagnostic_emit(const TqKernelDiagnostic& record,
                                      const TqTq4RawGeometry& geometry,
                                      const void* kv_address, uint32_t slice,
                                      uint32_t slices, uint32_t status) {
  // Calibrate empty timer pairs AFTER measured work, never subtract the
  // result from stage counters. Logging/calibration can perturb other slices;
  // this package must remain ineligible for ordinary latency tables.
  constexpr uint32_t kCalibrationPairs = 16;
  uint64_t calibration_min = std::numeric_limits<uint64_t>::max();
  uint64_t calibration_sum = 0;
  for (uint32_t i = 0; i < kCalibrationPairs; ++i) {
    const auto begin = tq_kernel_diagnostic_clock();
    const auto delta = tq_kernel_diagnostic_clock() - begin;
    calibration_min = delta < calibration_min ? delta : calibration_min;
    calibration_sum += delta;
  }
#if defined(__hexagon__)
// FARF has a documented FastRPC-to-logcat transport independent of QNN's
// backend callback. Static messages need an empty <host-executable>.farf file
// on ADSP_LIBRARY_PATH; keep that file in the isolated diagnostic overlay.
// Six bounded frames avoid the legacy 256-byte FARF/relay buffer limit. Each
// frame is at most 166 bytes including newline even at uint64/uint32 maxima.
// The logical record identity is (start,slice); consumers require all six
// parts exactly once and must not infer execution order from delivery order.
#define TQ_KERNEL_DIAGNOSTIC_PART(part, format, ...) \
  FARF(ALWAYS, "TQ_KERNEL_DIAG v=2 id=%llu s=%u p=" #part " n=6" format "\n", \
       static_cast<unsigned long long>(record.start), static_cast<unsigned>(slice), \
       __VA_ARGS__)
  TQ_KERNEL_DIAGNOSTIC_PART(0, " t=htp r=%u pos=%u seq=%u ns=%u",
      static_cast<unsigned>(geometry.rows), static_cast<unsigned>(geometry.position),
      static_cast<unsigned>(geometry.position + geometry.rows), static_cast<unsigned>(slices));
  TQ_KERNEL_DIAGNOSTIC_PART(1, " kv=%llu st=%u hz=19200000 e0=%llu",
      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(kv_address)),
      static_cast<unsigned>(status), static_cast<unsigned long long>(record.encode_start));
  TQ_KERNEL_DIAGNOSTIC_PART(2, " e1=%llu a0=%llu end=%llu",
      static_cast<unsigned long long>(record.encode_end),
      static_cast<unsigned long long>(record.attention_start),
      static_cast<unsigned long long>(record.end));
  TQ_KERNEL_DIAGNOSTIC_PART(3, " k=%llu qk=%llu sm=%llu",
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kKey]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kQk]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kSoftmax]));
  TQ_KERNEL_DIAGNOSTIC_PART(4, " vv=%llu pv=%llu no=%llu tv=%llu",
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kValue]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kPv]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kNormalize]),
      static_cast<unsigned long long>(record.token_visits));
  TQ_KERNEL_DIAGNOSTIC_PART(5, " nn=%llu tr=%llu cp=%u cm=%llu cs=%llu",
      static_cast<unsigned long long>(record.normalizations),
      static_cast<unsigned long long>(record.timer_reads), static_cast<unsigned>(kCalibrationPairs),
      static_cast<unsigned long long>(calibration_min), static_cast<unsigned long long>(calibration_sum));
#undef TQ_KERNEL_DIAGNOSTIC_PART
#else
#define TQ_KERNEL_DIAGNOSTIC_LOG std::printf
#define TQ_KERNEL_DIAGNOSTIC_TARGET "host_test"
  // Host parity tests retain their single-record schema. kv is an opaque association
  // key, NOT a layer number. Consumers must validate occurrence/slice coverage
  // and DSP intervals; asynchronous log delivery order is not execution order.
  TQ_KERNEL_DIAGNOSTIC_LOG(
      "TQ_KERNEL_DIAG schema=1 target=" TQ_KERNEL_DIAGNOSTIC_TARGET
      " kind=chunk rows=%u position=%u sequence=%u slice=%u slices=%u kv=%llu"
      " start=%llu enc0=%llu enc1=%llu att0=%llu end=%llu"
      " k=%llu qk=%llu softmax=%llu v=%llu pv=%llu normalize=%llu"
      " token_visits=%llu normalizations=%llu timer_reads=%llu"
      " calibration_pairs=%u calibration_min=%llu calibration_sum=%llu"
      " status=%u hz=19200000\n",
      static_cast<unsigned>(geometry.rows), static_cast<unsigned>(geometry.position),
      static_cast<unsigned>(geometry.position + geometry.rows), static_cast<unsigned>(slice),
      static_cast<unsigned>(slices),
      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(kv_address)),
      static_cast<unsigned long long>(record.start),
      static_cast<unsigned long long>(record.encode_start),
      static_cast<unsigned long long>(record.encode_end),
      static_cast<unsigned long long>(record.attention_start),
      static_cast<unsigned long long>(record.end),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kKey]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kQk]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kSoftmax]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kValue]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kPv]),
      static_cast<unsigned long long>(record.stage[TqKernelDiagnostic::kNormalize]),
      static_cast<unsigned long long>(record.token_visits),
      static_cast<unsigned long long>(record.normalizations),
      static_cast<unsigned long long>(record.timer_reads),
      static_cast<unsigned>(kCalibrationPairs),
      static_cast<unsigned long long>(calibration_min),
      static_cast<unsigned long long>(calibration_sum), static_cast<unsigned>(status));
#undef TQ_KERNEL_DIAGNOSTIC_TARGET
#undef TQ_KERNEL_DIAGNOSTIC_LOG
#endif
}

// Private diagnostic-only entry. Existing raw callers/signatures stay intact;
// only the integrated wrapper passes its invocation-local per-slice record.
extern "C" uint32_t tqDecodeAttentionTq4RawDiagnostic(
    QHPI_RuntimeHandle*, const TqTq4RawGeometry*, const float* const*, const float*,
    const uint8_t*, const uint8_t*, const Float16*, const Float16*, float*,
    float*, uint64_t, const TqTq4RawCurrent*, TqKernelDiagnostic*);
#endif
