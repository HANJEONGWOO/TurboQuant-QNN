// =============================================================================
// Phase-3D adapter verification harness.
//
// Drives the PRODUCTION adapter tq_kv_append_htp() (device/tq_kv_append_htp.cpp)
// against the REAL tq_kv_append_cpu over a single shared rpcmem/ION KV
// allocation, for fp16 and tq4-lm-wht, and byte-compares the whole allocation.
//
// Positive case (--case parity):
//   CPU appends into a production MappedKvCache/MappedFp16KvCache; the adapter
//   appends the same K/V into an rpcmem copy of that allocation; the entire
//   allocation must match byte for byte, and the adapter counters must show
//   1 append call, kv_heads*2 executes and zero KV-output staging copies.
//
// Negative cases: every one asserts, as a real check (not a comment), that
//   (a) the adapter returned a non-OK status,
//   (b) the ENTIRE KV allocation -- payload, TQ4 norm metadata, header and
//       sequence metadata -- is byte-identical to the pre-call snapshot, so no
//       partial write and no metadata commit happened, and
//   (c) htp_append_calls and graph_executes did not advance (no execute),
// which together are the fail-closed contract.
// =============================================================================
#include "turboquant_custom_op_api.h"

#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern "C" void* tq_test_make_fp16_cache(const char*, uint32_t, uint32_t, uint32_t,
                                         uint32_t, const char*, TqKvBufferDescriptor*);
extern "C" void* tq_test_make_tq4_cache(const char*, uint32_t, uint32_t, uint32_t,
                                        uint32_t, const char*, TqKvBufferDescriptor*);
extern "C" void tq_test_fp16_set_committed(const TqKvBufferDescriptor*, uint32_t, uint32_t);
extern "C" void tq_test_fp16_free(void*);
extern "C" void tq_test_tq4_free(void*);
extern "C" uint32_t tq_kv_append_cpu(const TqKvAppendInvocation*);
extern "C" uint32_t tq_kv_append_htp(const TqKvAppendInvocation*);
extern "C" uint32_t tq_kv_append_htp_configure(const char*, const char*, const char*,
                                               const char*, const char*, const char*,
                                               const char*);
extern "C" void tq_kv_append_htp_counters(uint64_t*, uint64_t*, uint64_t*, uint64_t*,
                                          uint64_t*, uint64_t*, uint64_t*, uint64_t*);
extern "C" void tq_kv_append_htp_timings(uint64_t*, uint64_t*, uint64_t*);
extern "C" void tq_kv_append_htp_reset_counters(void);
extern "C" void tq_kv_append_htp_shutdown(void);

namespace {

using RpcAllocFn = void* (*)(int, uint32_t, int);
using RpcFreeFn = void (*)(void*);
const char* kAbiHex =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

RpcAllocFn g_alloc = nullptr;
RpcFreeFn g_free = nullptr;

struct Counters {
  uint64_t calls = 0, executes = 0, input_copies = 0, input_bytes = 0;
  uint64_t staging = 0, persistent_regs = 0, transient_regs = 0, rejected = 0;
};
Counters snapshot_counters() {
  Counters c;
  tq_kv_append_htp_counters(&c.calls, &c.executes, &c.input_copies, &c.input_bytes,
                            &c.staging, &c.persistent_regs, &c.transient_regs, &c.rejected);
  return c;
}

// Point every descriptor pointer at the given base, preserving the FP16 rule
// that TQ4-only metadata pointers stay null.
void rebase(TqKvBufferDescriptor* d, uint8_t* base) {
  d->allocation_base = base;
  d->header_metadata = base;
  d->sequence_metadata = base + d->sequence_metadata_offset;
  d->packed_k_buffer = base + d->packed_k_offset;
  d->packed_v_buffer = base + d->packed_v_offset;
  d->k_metadata = (d->k_metadata != nullptr) ? base + d->k_metadata_offset : nullptr;
  d->v_metadata = (d->v_metadata != nullptr) ? base + d->v_metadata_offset : nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "tq4", category = "random", test_case = "parity";
  std::string backend = "libQnnHtp.so", arm = "libOpPkgExample_arm.so";
  std::string v81 = "libOpPkgExample_v81skel.so";
  std::string f16d = "libqnn_tqkv_decode.so", f16p = "libqnn_tqkv_prefill.so";
  std::string t4d = "libqnn_tq4_decode.so", t4p = "libqnn_tq4_prefill.so";
  uint32_t layer = 1, position = 5, rows = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--kv-mode") mode = next();
    else if (a == "--rows") rows = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--layer") layer = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--position") position = static_cast<uint32_t>(std::stoul(next()));
    else if (a == "--category") category = next();
    else if (a == "--case") test_case = next();
    else if (a == "--backend") backend = next();
    else if (a == "--arm") arm = next();
    else if (a == "--v81") v81 = next();
    else if (a == "--f16d") f16d = next();
    else if (a == "--f16p") f16p = next();
    else if (a == "--t4d") t4d = next();
    else if (a == "--t4p") t4p = next();
  }
  const bool tq4 = (mode == "tq4" || mode == "tq4-lm-wht");
  const uint32_t heads = 8, D = 128, max_tokens = 64, layers = 2;

  // ---- deployment configuration (negative cases deliberately corrupt it) ----
  std::string cfg_v81 = v81, cfg_t4d = t4d, cfg_f16d = f16d;
  if (test_case == "missing-package") cfg_v81 = "libOpPkgExample_DOES_NOT_EXIST.so";
  if (test_case == "missing-model") { cfg_t4d = "libqnn_MISSING.so"; cfg_f16d = "libqnn_MISSING.so"; }
  if (tq_kv_append_htp_configure(backend.c_str(), arm.c_str(), cfg_v81.c_str(),
                                 cfg_f16d.c_str(), f16p.c_str(), cfg_t4d.c_str(),
                                 t4p.c_str()) != TQ_STATUS_OK) {
    std::printf("FATAL: configure failed\n");
    return 2;
  }
  if (test_case == "repeat-config") {
    // configure/shutdown repeatedly: must be safe and leave a usable adapter.
    for (int i = 0; i < 3; ++i) {
      tq_kv_append_htp_shutdown();
      if (tq_kv_append_htp_configure(backend.c_str(), arm.c_str(), v81.c_str(),
                                     f16d.c_str(), f16p.c_str(), t4d.c_str(),
                                     t4p.c_str()) != TQ_STATUS_OK) {
        std::printf("FAIL repeat-config: reconfigure rejected\n");
        return 1;
      }
    }
    tq_kv_append_htp_shutdown();
    tq_kv_append_htp_shutdown();   // double shutdown must not crash
    tq_kv_append_htp_configure(backend.c_str(), arm.c_str(), v81.c_str(), f16d.c_str(),
                               f16p.c_str(), t4d.c_str(), t4p.c_str());
  }

  // ---- transforms ----
  std::vector<float> siK(D), soK(D), siV(D), soV(D), cbK(16), cbV(16);
  auto sign = [](uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; return (x & 1u) ? 1.0f : -1.0f;
  };
  for (uint32_t i = 0; i < D; ++i) {
    siK[i] = sign(i * 2 + 1); soK[i] = sign(i * 2 + 7);
    siV[i] = sign(i * 3 + 5); soV[i] = sign(i * 3 + 11);
  }
  for (size_t j = 0; j < 16; ++j) {
    const float t = (static_cast<float>(j) - 7.5f) / 7.5f;
    cbK[j] = t * 0.9f;
    cbV[j] = t * 0.75f + 0.02f * t * t * t;
  }
  for (size_t j = 1; j < 16; ++j) {
    if (cbK[j] <= cbK[j - 1]) cbK[j] = cbK[j - 1] + 1e-4f;
    if (cbV[j] <= cbV[j - 1]) cbV[j] = cbV[j - 1] + 1e-4f;
  }

  // ---- production CPU reference cache ----
  const std::string path = tq4 ? "htp_probe_tq4.bin" : "htp_probe_fp16.bin";
  std::remove(path.c_str());
  TqKvBufferDescriptor cpu_desc{};
  void* cache = tq4 ? tq_test_make_tq4_cache(path.c_str(), layers, heads, D, max_tokens,
                                             kAbiHex, &cpu_desc)
                    : tq_test_make_fp16_cache(path.c_str(), layers, heads, D, max_tokens,
                                              kAbiHex, &cpu_desc);
  if (cache == nullptr) { std::printf("FATAL: cache creation failed\n"); return 2; }
  tq_test_fp16_set_committed(&cpu_desc, layer, position);
  uint8_t* cpu_base = cpu_desc.allocation_base;
  const uint64_t total = cpu_desc.allocation_bytes;

  // ---- test vectors ----
  const uint64_t elements = static_cast<uint64_t>(rows) * heads * D;
  std::vector<float> knew(elements, 0.0f), vnew(elements, 0.0f);
  uint32_t state = 0x51edu ^ (layer * 131u + position * 17u + rows * 7u);
  auto rnd = [&]() {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>(state >> 9) / static_cast<float>(1 << 22)) - 1.0f;
  };
  for (uint64_t i = 0; i < elements; ++i) {
    if (category == "zero") { knew[i] = 0.0f; vnew[i] = 0.0f; }
    else if (category == "impulse") {
      knew[i] = ((i % D) == 0) ? 3.5f : 0.0f;
      vnew[i] = ((i % D) == 0) ? 2.0f : 0.0f;
    } else { knew[i] = rnd() * 6.0f; vnew[i] = rnd() * 6.0f; }
  }
  if (test_case == "nan") {
    knew[3 * D + 7] = std::nanf("");
    vnew[5 * D + 11] = std::numeric_limits<float>::infinity();
  }

  // ---- shared rpcmem KV allocation (or a deliberately non-rpcmem one) ----
  void* rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
  if (rpc == nullptr) { std::printf("FATAL: libcdsprpc.so\n"); return 2; }
  g_alloc = reinterpret_cast<RpcAllocFn>(dlsym(rpc, "rpcmem_alloc"));
  g_free = reinterpret_cast<RpcFreeFn>(dlsym(rpc, "rpcmem_free"));
  if (g_alloc == nullptr || g_free == nullptr) { std::printf("FATAL: rpcmem syms\n"); return 2; }

  // not-rpcmem: a correctly 64-byte-aligned host allocation, so the descriptor
  // validator passes and the case actually exercises the rpcmem/ION check.
  const bool use_malloc = (test_case == "not-rpcmem");
  const size_t aligned_total = (static_cast<size_t>(total) + 63u) & ~static_cast<size_t>(63u);
  void* kv = nullptr;
  if (use_malloc) {
    if (posix_memalign(&kv, 64, aligned_total) != 0) kv = nullptr;
  } else {
    kv = g_alloc(25, 1, static_cast<int>(total));
  }
  if (kv == nullptr) { std::printf("FATAL: KV alloc\n"); return 2; }
  std::memcpy(kv, cpu_base, static_cast<size_t>(total));

  // poison the payload region of BOTH copies identically, before either append
  const uint64_t payload_offset = cpu_desc.packed_k_offset;
  std::memset(cpu_base + payload_offset, 0xC3, static_cast<size_t>(total - payload_offset));
  std::memset(static_cast<uint8_t*>(kv) + payload_offset, 0xC3,
              static_cast<size_t>(total - payload_offset));

  // ---- build the HTP descriptor: rebase EVERY pointer onto the shared buffer ----
  TqKvBufferDescriptor htp_desc = cpu_desc;
  rebase(&htp_desc, static_cast<uint8_t*>(kv));
  htp_desc.allocation_identity = 0xABCDEF01u;

  auto fill = [&](TqKvAppendInvocation* iv, const TqKvBufferDescriptor* d,
                  TqKvAppendMetrics* m, char* err) {
    iv->kv_buffer = d;
    iv->k_new = TqConstTensorF32{knew.data(), elements};
    iv->v_new = TqConstTensorF32{vnew.data(), elements};
    if (tq4) {
      iv->k_transform = TqTransformDescriptor{siK.data(), soK.data(), D, cbK.data(), 16};
      iv->v_transform = TqTransformDescriptor{siV.data(), soV.data(), D, cbV.data(), 16};
    }
    iv->layer = layer; iv->position = position; iv->rows = rows;
    iv->kv_heads = heads; iv->head_dim = D; iv->collect_performance = 0;
    iv->metrics = m; iv->error_message = err; iv->error_message_bytes = 256;
  };

  // ---- CPU reference append (skipped for negative cases: they must not write) ----
  const bool positive = (test_case == "parity" || test_case == "repeat-config" ||
                        test_case == "mid-execute-retry");
  uint32_t cpu_rc = TQ_STATUS_OK;
  TqKvAppendMetrics cpu_metrics{};
  char cpu_err[256] = {0};
  if (positive) {
    TqKvAppendInvocation cpu_inv{};
    fill(&cpu_inv, &cpu_desc, &cpu_metrics, cpu_err);
    cpu_rc = tq_kv_append_cpu(&cpu_inv);
    if (cpu_rc != TQ_STATUS_OK) {
      std::printf("FATAL: CPU reference append failed: %s\n", cpu_err);
      return 2;
    }
  }

  // ---- HTP invocation, corrupted per negative case ----
  TqKvAppendMetrics htp_metrics{};
  char htp_err[256] = {0};
  TqKvAppendInvocation htp_inv{};
  fill(&htp_inv, &htp_desc, &htp_metrics, htp_err);
  TqKvBufferDescriptor broken = htp_desc;   // storage for descriptor corruption

  if (test_case == "bad-descriptor") {
    broken.num_layers = 0;                  // geometry no longer matches the header
    htp_inv.kv_buffer = &broken;
  } else if (test_case == "bad-struct-version") {
    broken.struct_version = 99;
    htp_inv.kv_buffer = &broken;
  } else if (test_case == "bad-transform-null") {
    htp_inv.k_transform.signs_in = nullptr;
  } else if (test_case == "bad-transform-count") {
    htp_inv.k_transform.signs_count = D - 1;
  } else if (test_case == "bad-codebook-unsorted") {
    std::swap(cbK[3u], cbK[9u]);
  } else if (test_case == "bad-codebook-nonfinite") {
    cbK[5u] = std::nanf("");
  } else if (test_case == "bad-element-count") {
    htp_inv.k_new.element_count = elements - 1;
  } else if (test_case == "bad-collect-perf") {
    htp_inv.collect_performance = 7;
  } else if (test_case == "bad-position") {
    htp_inv.position = position + 1;        // != committed_tokens
  } else if (test_case == "overflow-rows") {
    // driven from the CLI: --rows 16 --position 63 with committed_tokens=63 keeps
    // element_count consistent so the capacity check is the one that fires.
  } else if (test_case == "null-metrics") {
    htp_inv.metrics = nullptr;
  }

  // ---- mid-execute failure + retry contract --------------------------------
  // Proves the adapter portion of the documented contract on hardware: a
  // failure after some completed executes leaves only target UNCOMMITTED slots
  // written, keeps sequence metadata and every other byte untouched, and a
  // clean retry reproduces the CPU result byte for byte.  The full-model runner
  // separately guarantees by control flow that a non-OK append cannot reach
  // attention or the application metadata commit.
  if (test_case == "mid-execute-retry") {
    std::vector<uint8_t> pre(static_cast<size_t>(total));
    std::memcpy(pre.data(), kv, static_cast<size_t>(total));
    // Mark the only byte ranges this invocation is allowed to change.  This
    // catches corruption of prior committed tokens, another layer/head, the KV
    // header/sequence metadata, alignment gaps, or unused planes.
    std::vector<uint8_t> target_bytes(static_cast<size_t>(total), 0);
    auto allow_range = [&](uint64_t offset, uint64_t bytes) {
      if (offset > total || bytes > total - offset) {
        std::printf("FATAL: target range exceeds allocation\n");
        return false;
      }
      for (uint64_t i = 0; i < bytes; ++i) {
        target_bytes[static_cast<size_t>(offset + i)] = 1;
      }
      return true;
    };
    bool target_geometry_ok = true;
    for (uint32_t head = 0; head < heads; ++head) {
      const uint64_t packed_head =
          static_cast<uint64_t>(layer) * cpu_desc.packed_layer_stride +
          static_cast<uint64_t>(head) * cpu_desc.packed_head_stride +
          static_cast<uint64_t>(position) * cpu_desc.packed_token_bytes;
      const uint64_t packed_bytes =
          static_cast<uint64_t>(rows) * cpu_desc.packed_token_bytes;
      target_geometry_ok =
          allow_range(cpu_desc.packed_k_offset + packed_head, packed_bytes) &&
          target_geometry_ok;
      target_geometry_ok =
          allow_range(cpu_desc.packed_v_offset + packed_head, packed_bytes) &&
          target_geometry_ok;
      if (tq4) {
        const uint64_t metadata_head =
            static_cast<uint64_t>(layer) * cpu_desc.metadata_layer_stride +
            static_cast<uint64_t>(head) * cpu_desc.metadata_head_stride +
            static_cast<uint64_t>(position) * cpu_desc.metadata_token_bytes;
        const uint64_t metadata_bytes =
            static_cast<uint64_t>(rows) * cpu_desc.metadata_token_bytes;
        target_geometry_ok =
            allow_range(cpu_desc.k_metadata_offset + metadata_head, metadata_bytes) &&
            target_geometry_ok;
        target_geometry_ok =
            allow_range(cpu_desc.v_metadata_offset + metadata_head, metadata_bytes) &&
            target_geometry_ok;
      }
    }
    if (!target_geometry_ok) return 2;
    tq_kv_append_htp_reset_counters();
    // Executes run head-major, K then V.  Fail after exactly half of the
    // kv_heads*2 graph executes have completed and updated target slots.
    const unsigned inject_after = heads;
    setenv("TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES",
           std::to_string(inject_after).c_str(), 1);
    const uint32_t failed_rc = tq_kv_append_htp(&htp_inv);
    const std::string failed_message(htp_err);
    const Counters after_fail = snapshot_counters();
    bool payload_touched = false;
    bool outside_target_touched = false;
    const uint8_t* failed_bytes = static_cast<const uint8_t*>(kv);
    for (uint64_t i = 0; i < total; ++i) {
      if (pre[static_cast<size_t>(i)] == failed_bytes[i]) continue;
      if (target_bytes[static_cast<size_t>(i)] != 0) payload_touched = true;
      else outside_target_touched = true;
    }
    // committed metadata region = header + sequence metadata (everything below
    // the first payload plane) must be identical.
    const size_t metadata_bytes = static_cast<size_t>(cpu_desc.packed_k_offset);
    const bool metadata_touched =
        std::memcmp(pre.data(), kv, metadata_bytes) != 0;

    // Retry cleanly on the SAME live session: no shutdown, no reconfigure --
    // that is what a caller would actually do after a failed append.
    unsetenv("TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES");
    const uint32_t retry_rc = tq_kv_append_htp(&htp_inv);
    uint64_t mismatches = 0, first = UINT64_MAX;
    for (uint64_t i = 0; i < total; ++i) {
      if (cpu_base[i] != static_cast<uint8_t*>(kv)[i]) {
        if (first == UINT64_MAX) first = i;
        ++mismatches;
      }
    }
    std::printf("MID_EXECUTE mode=%s fail_after=%u failed_rc=%u msg='%s' "
                "executes_before_failure=%llu payload_touched=%d "
                "outside_target_touched=%d committed_metadata_touched=%d\n",
                mode.c_str(), inject_after, failed_rc, failed_message.c_str(),
                (unsigned long long)after_fail.executes, payload_touched ? 1 : 0,
                outside_target_touched ? 1 : 0,
                metadata_touched ? 1 : 0);
    std::printf("RETRY rc=%u PARITY mismatches=%llu\n", retry_rc,
                (unsigned long long)mismatches);
    const bool ok = failed_rc != TQ_STATUS_OK && payload_touched &&
                    !outside_target_touched && !metadata_touched &&
                    after_fail.calls == 0 && after_fail.executes == inject_after &&
                    after_fail.rejected == 1 &&
                    failed_message.find("TQ_KV_APPEND_HTP_FAIL_AFTER_EXECUTES") !=
                        std::string::npos &&
                    retry_rc == TQ_STATUS_OK && mismatches == 0;
    std::printf("%s: failure changed only target uncommitted slots, left sequence "
                "metadata intact, and a clean retry is byte-identical to "
                "tq_kv_append_cpu (mode=%s)\n",
                ok ? "PASS" : "FAIL", mode.c_str());
    if (!ok && mismatches != 0) {
      std::printf("  first mismatch at byte %llu\n", (unsigned long long)first);
    }
    tq_kv_append_htp_shutdown();
    if (use_malloc) std::free(kv); else g_free(kv);
    if (tq4) tq_test_tq4_free(cache); else tq_test_fp16_free(cache);
    return ok ? 0 : 1;
  }

  // ---- snapshot the entire allocation, then call ----
  std::vector<uint8_t> before(static_cast<size_t>(total));
  std::memcpy(before.data(), kv, static_cast<size_t>(total));
  tq_kv_append_htp_reset_counters();
  const Counters c0 = snapshot_counters();
  const uint32_t htp_rc = tq_kv_append_htp(&htp_inv);
  const Counters c1 = snapshot_counters();
  const bool buffer_changed =
      std::memcmp(before.data(), kv, static_cast<size_t>(total)) != 0;
  const uint64_t d_calls = c1.calls - c0.calls;
  const uint64_t d_execs = c1.executes - c0.executes;

  int result = 1;
  if (positive) {
    uint64_t mismatches = 0, first = UINT64_MAX;
    for (uint64_t i = 0; i < total; ++i) {
      if (cpu_base[i] != static_cast<uint8_t*>(kv)[i]) {
        if (first == UINT64_MAX) first = i;
        ++mismatches;
      }
    }
    const uint64_t expect_exec = static_cast<uint64_t>(heads) * 2;
    std::printf("CASE %s mode=%s cat=%s rows=%u layer=%u pos=%u total=%llu\n",
                test_case.c_str(), mode.c_str(), category.c_str(), rows, layer, position,
                static_cast<unsigned long long>(total));
    std::printf("COUNTERS calls=%llu executes=%llu(expected %llu) input_copies=%llu "
                "input_copy_bytes=%llu kv_output_staging=%llu persistent_regs=%llu "
                "transient_regs=%llu\n",
                (unsigned long long)c1.calls, (unsigned long long)c1.executes,
                (unsigned long long)expect_exec, (unsigned long long)c1.input_copies,
                (unsigned long long)c1.input_bytes, (unsigned long long)c1.staging,
                (unsigned long long)c1.persistent_regs,
                (unsigned long long)c1.transient_regs);
    uint64_t exec_ns = 0, copy_ns = 0, total_ns = 0;
    tq_kv_append_htp_timings(&exec_ns, &copy_ns, &total_ns);
    std::printf("TIMING execute_ns=%llu input_copy_ns=%llu append_total_ns=%llu\n",
                (unsigned long long)exec_ns, (unsigned long long)copy_ns,
                (unsigned long long)total_ns);
    std::printf("PARITY mismatches=%llu\n", (unsigned long long)mismatches);
    const bool ok = (htp_rc == TQ_STATUS_OK) && mismatches == 0 && c1.calls == 1 &&
                    c1.executes == expect_exec && c1.staging == 0;
    if (ok) {
      std::printf("PASS: tq_kv_append_htp byte-identical to real tq_kv_append_cpu "
                  "(mode=%s); kv_output_staging=0\n", mode.c_str());
      result = 0;
    } else if (mismatches != 0) {
      std::printf("FAIL: first mismatch at byte %llu (cpu=0x%02x htp=0x%02x)\n",
                  (unsigned long long)first, cpu_base[first],
                  static_cast<uint8_t*>(kv)[first]);
    } else {
      std::printf("FAIL: rc=%u or counter check (calls/executes/staging)\n", htp_rc);
    }
  } else {
    // Negative: non-OK status AND untouched allocation AND no execute.
    const bool ok = (htp_rc != TQ_STATUS_OK) && !buffer_changed && d_calls == 0 &&
                    d_execs == 0;
    std::printf("CASE %s mode=%s rc=%u msg='%s' delta_calls=%llu delta_execs=%llu "
                "buffer_changed=%d\n",
                test_case.c_str(), mode.c_str(), htp_rc, htp_err,
                (unsigned long long)d_calls, (unsigned long long)d_execs,
                buffer_changed ? 1 : 0);
    std::printf("%s: fail-closed (non-OK, KV allocation byte-identical incl. header and "
                "sequence metadata, no execute, no CPU fallback)\n", ok ? "PASS" : "FAIL");
    result = ok ? 0 : 1;
  }

  tq_kv_append_htp_shutdown();
  if (use_malloc) std::free(kv); else g_free(kv);
  if (tq4) tq_test_tq4_free(cache); else tq_test_fp16_free(cache);
  return result;
}
