// Hardware-only verification of the production all-head current-slot adapter.
// Two chunks, every head and both layers; compare the complete allocation to
// the actual CPU append after EACH call. No timing/performance claim is made.
#include "tq_kv_append_slots_api.h"

#include <dlfcn.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void* tq_test_make_fp16_cache(const char*, uint32_t, uint32_t, uint32_t,
                                         uint32_t, const char*, TqKvBufferDescriptor*);
extern "C" void* tq_test_make_tq4_cache(const char*, uint32_t, uint32_t, uint32_t,
                                        uint32_t, const char*, TqKvBufferDescriptor*);
extern "C" void tq_test_fp16_set_committed(const TqKvBufferDescriptor*, uint32_t, uint32_t);
extern "C" void tq_test_fp16_free(void*);
extern "C" void tq_test_tq4_free(void*);
extern "C" uint32_t tq_kv_append_htp(const TqKvAppendInvocation*);
extern "C" uint32_t tq_kv_append_htp_configure(const char*, const char*, const char*,
                                               const char*, const char*, const char*, const char*);
extern "C" uint32_t tq_kv_append_htp_configure_layer_models(
    const char*, const char*, const char*, const char*);
extern "C" uint32_t tq_kv_append_htp_set_granularity(uint32_t);
extern "C" uint32_t tq_kv_append_htp_prepare_layer(
    uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, char*, uint64_t);
extern "C" void tq_kv_append_htp_counters(uint64_t*, uint64_t*, uint64_t*, uint64_t*,
                                          uint64_t*, uint64_t*, uint64_t*, uint64_t*);
extern "C" void tq_kv_append_htp_shutdown(void);

namespace {
using RpcAlloc = void* (*)(int, uint32_t, int);
using RpcFree = void (*)(void*);
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
struct Resources {
  void* cpu_cache = nullptr;
  void* rpc_library = nullptr;
  void* rpc_kv = nullptr;
  RpcFree rpc_free = nullptr;
  bool tq4 = false;
  std::string path;
  ~Resources() {
    tq_kv_append_htp_shutdown();
    if (rpc_kv != nullptr && rpc_free != nullptr) rpc_free(rpc_kv);
    if (cpu_cache != nullptr) {
      if (tq4) tq_test_tq4_free(cpu_cache);
      else tq_test_fp16_free(cpu_cache);
    }
    if (rpc_library != nullptr) dlclose(rpc_library);
    if (!path.empty()) (void)std::remove(path.c_str());
  }
};
void rebase(TqKvBufferDescriptor* buffer, uint8_t* base) {
  buffer->allocation_base = base;
  buffer->header_metadata = base;
  buffer->sequence_metadata = base + buffer->sequence_metadata_offset;
  buffer->packed_k_buffer = base + buffer->packed_k_offset;
  buffer->packed_v_buffer = base + buffer->packed_v_offset;
  buffer->k_metadata = buffer->k_metadata != nullptr ? base + buffer->k_metadata_offset : nullptr;
  buffer->v_metadata = buffer->v_metadata != nullptr ? base + buffer->v_metadata_offset : nullptr;
}
struct Counts {
  uint64_t calls = 0, executes = 0, staging = 0, persistent = 0, transient = 0;
};
Counts counters() {
  Counts value;
  tq_kv_append_htp_counters(&value.calls, &value.executes, nullptr, nullptr,
                            &value.staging, &value.persistent, &value.transient, nullptr);
  return value;
}
void same_allocation(const TqKvBufferDescriptor& cpu, const TqKvBufferDescriptor& htp) {
  for (uint64_t offset = 0; offset < cpu.allocation_bytes; ++offset) {
    if (cpu.allocation_base[offset] != htp.allocation_base[offset]) {
      throw std::runtime_error("whole-allocation byte mismatch at offset " +
          std::to_string(offset) + " cpu=" + std::to_string(cpu.allocation_base[offset]) +
          " htp=" + std::to_string(htp.allocation_base[offset]));
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string adapter = ".", backend = "libQnnHtp.so", mode = "tq4";
    uint32_t rows = 128;
    for (int index = 1; index < argc; ++index) {
      const std::string option = argv[index];
      require(index + 1 < argc, "missing option value");
      const std::string value = argv[++index];
      if (option == "--adapter-dir") adapter = value;
      else if (option == "--backend") backend = value;
      else if (option == "--kv-mode") mode = value;
      else if (option == "--rows") {
        require(value == "1" || value == "16" || value == "128", "rows must be 1, 16 or 128");
        rows = static_cast<uint32_t>(std::stoul(value));
      } else throw std::runtime_error("unknown option " + option);
    }
    require(mode == "fp16" || mode == "tq4" || mode == "tq4-lm-wht", "unknown KV mode");
    Resources resources;
    resources.tq4 = mode != "fp16";
    const auto path = [&](const std::string& file) { return adapter + "/" + file; };
    const std::string label = rows == 1 ? "decode" : "prefill_r" + std::to_string(rows);
    const std::string fp_decode = path("libqnn_tqea_layer_fp16_decode.so");
    const std::string fp_prefill = path("libqnn_tqea_layer_fp16_" + label + ".so");
    const std::string tq_decode = path("libqnn_tqea_layer_tq4_decode.so");
    const std::string tq_prefill = path("libqnn_tqea_layer_tq4_" + label + ".so");
    require(tq_kv_append_htp_configure(backend.c_str(), path("libOpPkgExample_arm.so").c_str(),
                "libOpPkgExample_v81skel.so", "", "", "", "") == TQ_STATUS_OK,
            "append configure failed");
    require(tq_kv_append_htp_configure_layer_models(fp_decode.c_str(), fp_prefill.c_str(),
                tq_decode.c_str(), tq_prefill.c_str()) == TQ_STATUS_OK, "layer model configure failed");
    require(tq_kv_append_htp_set_granularity(TQ_EXECUTION_GRANULARITY_LAYER) == TQ_STATUS_OK,
            "layer dispatch configure failed");
    constexpr uint32_t layers = 2, heads = 8, dim = 128, capacity = 1024;
    constexpr const char* abi = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    char temporary[] = "/data/local/tmp/tq-layer-slots-XXXXXX";
    const int fd = mkstemp(temporary);
    require(fd >= 0, "temporary reference cache failed");
    (void)close(fd);
    resources.path = temporary;
    TqKvBufferDescriptor cpu{};
    resources.cpu_cache = resources.tq4
        ? tq_test_make_tq4_cache(resources.path.c_str(), layers, heads, dim, capacity, abi, &cpu)
        : tq_test_make_fp16_cache(resources.path.c_str(), layers, heads, dim, capacity, abi, &cpu);
    require(resources.cpu_cache != nullptr, "CPU reference cache creation failed");
    require(cpu.allocation_bytes <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
            "test allocation exceeds rpcmem limit");
    resources.rpc_library = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    require(resources.rpc_library != nullptr, "rpcmem library missing");
    const auto allocate = reinterpret_cast<RpcAlloc>(dlsym(resources.rpc_library, "rpcmem_alloc"));
    resources.rpc_free = reinterpret_cast<RpcFree>(dlsym(resources.rpc_library, "rpcmem_free"));
    require(allocate != nullptr && resources.rpc_free != nullptr, "rpcmem symbols missing");
    resources.rpc_kv = allocate(25, 1, static_cast<int>(cpu.allocation_bytes));
    require(resources.rpc_kv != nullptr, "rpcmem KV allocation failed");
    const size_t bytes = static_cast<size_t>(cpu.allocation_bytes);
    // Initial fixture copy/poisoning is outside append and cannot hide later
    // corruption: no further whole-allocation copy occurs during the test.
    std::memset(cpu.allocation_base + cpu.packed_k_offset, 0xc3,
                bytes - static_cast<size_t>(cpu.packed_k_offset));
    std::memcpy(resources.rpc_kv, cpu.allocation_base, bytes);
    TqKvBufferDescriptor htp = cpu;
    rebase(&htp, static_cast<uint8_t*>(resources.rpc_kv));
    htp.allocation_identity = UINT64_C(0xabcdef31);
    char error[512]{};
    const auto check_status = [&](uint32_t status) { require(status == TQ_STATUS_OK, error); };
    check_status(tq_kv_append_htp_prepare_layer(htp.allocation_identity, htp.encoding, rows,
                 heads, dim, error, sizeof(error)));
    uint32_t row_shapes[] = {rows, rows}, positions[] = {0, rows};
    check_status(tq_kv_append_htp_prepare_layer_slots(&htp, row_shapes, positions, 2,
                 error, sizeof(error)));
    const Counts prepared = counters();
    require(prepared.executes == 0 && prepared.transient == 0 && prepared.staging == 0,
            "prepare unexpectedly executed or staged KV");
    same_allocation(cpu, htp);
    const uint64_t elements = static_cast<uint64_t>(rows) * heads * dim;
    std::vector<float> key(elements), value(elements), signs(dim), codebook(16);
    for (uint32_t index = 0; index < dim; ++index) signs[index] = index % 3 == 0 ? -1.f : 1.f;
    for (uint32_t index = 0; index < 16; ++index)
      codebook[index] = (static_cast<float>(index) - 7.5f) / 16.f;
    TqKvAppendMetrics cpu_metrics{}, htp_metrics{};
    TqKvAppendInvocation reference{}, candidate{};
    reference.kv_buffer = &cpu;
    reference.k_new = {key.data(), elements}; reference.v_new = {value.data(), elements};
    reference.k_transform = {signs.data(), signs.data(), dim, codebook.data(), 16};
    reference.v_transform = reference.k_transform;
    reference.rows = rows; reference.kv_heads = heads; reference.head_dim = dim;
    reference.metrics = &cpu_metrics; reference.error_message = error; reference.error_message_bytes = sizeof(error);
    uint32_t random = 0x13579bdu;
    for (uint32_t chunk = 0; chunk < 2; ++chunk) {
      for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint64_t index = 0; index < elements; ++index) {
          random = random * 1664525u + 1013904223u;
          key[index] = static_cast<float>(random >> 9) / 1048576.f - 4.f;
          random = random * 1664525u + 1013904223u;
          value[index] = static_cast<float>(random >> 9) / 1048576.f - 4.f;
        }
        reference.layer = layer; reference.position = chunk * rows;
        candidate = reference; candidate.kv_buffer = &htp; candidate.metrics = &htp_metrics;
        check_status(tq_kv_append_cpu(&reference));
        check_status(tq_kv_append_htp(&candidate));
        same_allocation(cpu, htp);
        const Counts after = counters();
        require(after.executes == static_cast<uint64_t>(chunk * layers + layer + 1) &&
                    after.calls == after.executes && after.persistent == prepared.persistent &&
                    after.transient == 0 && after.staging == 0,
                "append violated one-graph/no-registration/no-staging contract");
        std::printf("LAYER_SLOT_PARITY mode=%s rows=%u chunk=%u layer=%u allocation_bytes=%llu BYTE_EXACT\n",
                    mode.c_str(), rows, chunk, layer,
                    static_cast<unsigned long long>(cpu.allocation_bytes));
        tq_test_fp16_set_committed(&cpu, layer, (chunk + 1) * rows);
        tq_test_fp16_set_committed(&htp, layer, (chunk + 1) * rows);
      }
    }
    // A numerically valid next append outside the prepared schedule must not
    // write any byte or lazily register/execute a graph.
    candidate.position = rows * 2;
    const std::vector<uint8_t> before(htp.allocation_base, htp.allocation_base + bytes);
    const Counts before_reject = counters();
    require(tq_kv_append_htp(&candidate) != TQ_STATUS_OK, "unprepared slot was accepted");
    require(std::memcmp(before.data(), htp.allocation_base, bytes) == 0,
            "unprepared slot rejection modified KV");
    const Counts after_reject = counters();
    require(after_reject.executes == before_reject.executes &&
                after_reject.persistent == before_reject.persistent &&
                after_reject.transient == before_reject.transient,
            "unprepared slot rejection performed QNN work");
    std::printf("LAYER_SLOT_PROBE PASS mode=%s rows=%u chunks=2 layers=2 executes=4 transient_mem_registrations=0 unprepared_slot=REJECT\n",
                mode.c_str(), rows);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "LAYER_SLOT_PROBE FAIL %s\n", error.what());
    return 1;
  }
}
