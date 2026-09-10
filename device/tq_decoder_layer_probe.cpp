// Validation-only two-chunk probe for a native decoder-layer context.
// Snapshots here are test evidence, never part of the production decoder loop.
#include "tq_decoder_layer_api.h"
#include "QnnInterface.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Alloc = void* (*)(int, uint32_t, int);
using Free = void (*)(void*);

void diagnostic_log(const char* format, QnnLog_Level_t level,
                    uint64_t timestamp, va_list arguments) {
  std::fprintf(stderr, "QNN_DIAGNOSTIC level=%u timestamp=%llu ",
               static_cast<unsigned>(level), static_cast<unsigned long long>(timestamp));
  std::vfprintf(stderr, format, arguments);
  std::fputc('\n', stderr);
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
void check(Qnn_ErrorHandle_t status, const char* operation) {
  require(status == QNN_SUCCESS,
          std::string(operation) + " rc=" + std::to_string(status));
}
void adapter_ok(uint32_t status, const char* operation, const char* error) {
  require(status == TQ_STATUS_OK, std::string(operation) + ": " + error);
}
std::vector<uint8_t> read_file(const std::string& path, uint64_t bytes) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(file.good() && file.tellg() == static_cast<std::streamoff>(bytes),
          "unexpected input file size: " + path);
  std::vector<uint8_t> output(static_cast<size_t>(bytes));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(output.data()), static_cast<std::streamsize>(bytes));
  require(file.good(), "cannot read input: " + path);
  return output;
}

struct Runtime {
  void* library = nullptr;
  void* rpc_library = nullptr;
  QNN_INTERFACE_VER_TYPE qnn{};
  const QnnInterface_t* provider = nullptr;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  Qnn_LogHandle_t log = nullptr;
  Alloc alloc = nullptr;
  Free free_buffer = nullptr;
  ~Runtime() {
    if (device != nullptr) (void)qnn.deviceFree(device);
    if (backend != nullptr) (void)qnn.backendFree(backend);
    if (log != nullptr) (void)qnn.logFree(log);
    if (rpc_library != nullptr) dlclose(rpc_library);
    if (library != nullptr) dlclose(library);
  }
  void configure(const std::map<std::string, std::string>& args) {
    library = dlopen(args.at("backend").c_str(), RTLD_NOW | RTLD_GLOBAL);
    require(library != nullptr, "cannot open QNN HTP backend");
    using Providers = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto get = reinterpret_cast<Providers>(dlsym(library, "QnnInterface_getProviders"));
    require(get != nullptr, "missing QNN interface entry point");
    const QnnInterface_t** providers = nullptr;
    uint32_t count = 0;
    check(get(&providers, &count), "getProviders");
    for (uint32_t i = 0; providers != nullptr && i < count; ++i) {
      if (providers[i] != nullptr &&
          providers[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
          providers[i]->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) {
        provider = providers[i];
        break;
      }
    }
    require(provider != nullptr, "no compatible QNN provider");
    qnn = provider->QNN_INTERFACE_VER_NAME;
    if (const char* enabled = std::getenv("TQ_DECODER_LAYER_LOG")) {
      require(std::strcmp(enabled, "1") == 0, "TQ_DECODER_LAYER_LOG must be 1 or unset");
      check(qnn.logCreate(diagnostic_log, QNN_LOG_LEVEL_DEBUG, &log), "logCreate");
    }
    check(qnn.backendCreate(log, nullptr, &backend), "backendCreate");
    check(qnn.backendRegisterOpPackage(backend, args.at("arm").c_str(),
                                       "exampleInterfaceProvider", "CPU"),
          "register ARM package");
    check(qnn.backendRegisterOpPackage(backend, args.at("v81").c_str(),
                                       "exampleInterfaceProvider", "HTP"),
          "register V81 package");
    check(qnn.deviceCreate(nullptr, nullptr, &device), "deviceCreate");
    rpc_library = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    require(rpc_library != nullptr, "cannot open rpcmem library");
    alloc = reinterpret_cast<Alloc>(dlsym(rpc_library, "rpcmem_alloc"));
    free_buffer = reinterpret_cast<Free>(dlsym(rpc_library, "rpcmem_free"));
    require(alloc != nullptr && free_buffer != nullptr, "missing rpcmem APIs");
  }
};

struct Buffer {
  Runtime* runtime;
  uint8_t* data = nullptr;
  uint64_t bytes = 0;
  explicit Buffer(Runtime* owner) : runtime(owner) {}
  ~Buffer() { if (data != nullptr) runtime->free_buffer(data); }
  void allocate(uint64_t size) {
    require(size > 0 && size < static_cast<uint64_t>(std::numeric_limits<int>::max()),
            "probe allocation size invalid");
    data = static_cast<uint8_t*>(runtime->alloc(25, 1, static_cast<int>(size)));
    require(data != nullptr, "probe rpcmem_alloc failed");
    bytes = size;
    std::memset(data, 0, static_cast<size_t>(size));
  }
};
struct AdapterGuard {
  ~AdapterGuard() { tq_decoder_layer_htp_shutdown(); }
};

TqDecoderWorkspaceDescriptor make_workspace(Buffer* allocation, uint32_t rows,
                                            uint32_t hidden, uint32_t intermediate,
                                            uint32_t qheads, uint32_t kvheads) {
  TqDecoderWorkspaceDescriptor w{};
  w.struct_version = TQ_DECODER_RESIDENT_API_VERSION;
  w.struct_bytes = sizeof(w);
  w.rows = rows; w.hidden_size = hidden; w.intermediate_size = intermediate;
  w.query_heads = qheads; w.kv_heads = kvheads; w.head_dim = 128;
  uint64_t cursor = 0;
  auto add = [&](TqDecoderResidentTensor* tensor, uint32_t type,
                  uint32_t d1, uint32_t d2, uint32_t d3) {
    cursor = (cursor + 63) & ~UINT64_C(63);
    tensor->offset = cursor;
    tensor->element_count = static_cast<uint64_t>(d1) * d2 * d3;
    tensor->bytes = tensor->element_count * (type == TQ_DECODER_TENSOR_FLOAT32 ? 4 : 2);
    tensor->data_type = type;
    tensor->rank = 4;
    tensor->dimensions[0] = 1; tensor->dimensions[1] = d1;
    tensor->dimensions[2] = d2; tensor->dimensions[3] = d3;
    cursor += tensor->bytes;
  };
  for (auto* tensor : {&w.hidden_a, &w.hidden_b})
    add(tensor, TQ_DECODER_TENSOR_FLOAT32, 1, rows, hidden);
  for (auto* tensor : {&w.attention_norm, &w.attention_branch, &w.mlp_norm, &w.down})
    add(tensor, TQ_DECODER_TENSOR_FLOAT16, 1, rows, hidden);
  add(&w.q_projection, TQ_DECODER_TENSOR_FLOAT16, rows, qheads, 128);
  for (auto* tensor : {&w.k_projection, &w.v_projection})
    add(tensor, TQ_DECODER_TENSOR_FLOAT16, rows, kvheads, 128);
  for (auto* tensor : {&w.query, &w.attention_context})
    add(tensor, TQ_DECODER_TENSOR_FLOAT32, rows, qheads, 128);
  for (auto* tensor : {&w.key, &w.value})
    add(tensor, TQ_DECODER_TENSOR_FLOAT32, rows, kvheads, 128);
  add(&w.attention_context_fp16, TQ_DECODER_TENSOR_FLOAT16, rows, qheads, 128);
  for (auto* tensor : {&w.gate, &w.up, &w.gated})
    add(tensor, TQ_DECODER_TENSOR_FLOAT16, 1, rows, intermediate);
  allocation->allocate(cursor);
  w.allocation_base = allocation->data;
  w.allocation_bytes = allocation->bytes;
  w.allocation_identity = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(allocation->data));
  for (auto* tensor : {&w.hidden_a, &w.hidden_b, &w.attention_norm,
                       &w.q_projection, &w.k_projection, &w.v_projection,
                       &w.query, &w.key, &w.value, &w.attention_context,
                       &w.attention_context_fp16, &w.attention_branch,
                       &w.mlp_norm, &w.gate, &w.up, &w.gated, &w.down})
    tensor->data = allocation->data + tensor->offset;
  return w;
}

TqKvBufferDescriptor make_kv(Buffer* allocation, uint32_t kvheads, uint32_t capacity,
                             uint32_t cache_layers, uint32_t plane_alignment) {
  TqKvBufferDescriptor kv{};
  kv.struct_version = TQ_CUSTOM_OP_API_VERSION;
  kv.encoding = TQ_KV_ENCODING_TURBOQUANT4;
  kv.semantics = TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED;
  kv.alignment = 64;
  kv.num_layers = cache_layers; kv.num_kv_heads = kvheads;
  kv.head_dim = 128; kv.max_tokens = capacity;
  kv.packed_token_bytes = 64; kv.metadata_token_bytes = 2;
  kv.packed_head_stride = static_cast<uint64_t>(capacity) * 64;
  kv.packed_layer_stride = kv.packed_head_stride * kvheads;
  kv.metadata_head_stride = static_cast<uint64_t>(capacity) * 2;
  kv.metadata_layer_stride = kv.metadata_head_stride * kvheads;
  auto align = [plane_alignment](uint64_t value) {
    return (value + plane_alignment - 1) & ~(static_cast<uint64_t>(plane_alignment) - 1);
  };
  kv.sequence_metadata_offset = 256;
  // Canonical CURRENT_PACKED plane ordering. Default alignment64 reproduces
  // cache_geometry(); 128/4096 are explicit diagnostic controls only.
  kv.packed_k_offset = align(256 + static_cast<uint64_t>(cache_layers) * 64);
  kv.k_metadata_offset = align(kv.packed_k_offset + cache_layers * kv.packed_layer_stride);
  kv.packed_v_offset = align(kv.k_metadata_offset + cache_layers * kv.metadata_layer_stride);
  kv.v_metadata_offset = align(kv.packed_v_offset + cache_layers * kv.packed_layer_stride);
  allocation->allocate(align(kv.v_metadata_offset + cache_layers * kv.metadata_layer_stride));
  std::memset(allocation->data, 0xa5, static_cast<size_t>(allocation->bytes));
  kv.allocation_base = allocation->data; kv.allocation_bytes = allocation->bytes;
  kv.allocation_identity = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(allocation->data));
  kv.header_metadata = allocation->data;
  kv.sequence_metadata = allocation->data + kv.sequence_metadata_offset;
  std::memset(kv.sequence_metadata, 0, static_cast<size_t>(cache_layers) * 64);
  kv.packed_k_buffer = allocation->data + kv.packed_k_offset;
  kv.packed_v_buffer = allocation->data + kv.packed_v_offset;
  kv.k_metadata = allocation->data + kv.k_metadata_offset;
  kv.v_metadata = allocation->data + kv.v_metadata_offset;
  return kv;
}

bool check_outside_append(const TqKvBufferDescriptor& kv,
                           const std::vector<uint8_t>& before,
                           uint32_t position, uint32_t rows, const char* stage) {
  bool valid = true;
  for (uint64_t offset = 0; offset < kv.packed_k_offset; ++offset) {
    if (kv.allocation_base[offset] != before[offset]) {
      std::printf("DECODER_LAYER_PROBE_DIFF stage=%s plane=metadata byte=%llu old=%u new=%u\n",
                  stage, static_cast<unsigned long long>(offset),
                  static_cast<unsigned>(before[offset]),
                  static_cast<unsigned>(kv.allocation_base[offset]));
      valid = false;
      break;
    }
  }
  for (bool norm : {false, true}) {
    const uint64_t stride = norm ? kv.metadata_head_stride : kv.packed_head_stride;
    const uint64_t token_bytes = norm ? kv.metadata_token_bytes : kv.packed_token_bytes;
    for (bool value : {false, true}) {
      const uint64_t plane = norm ? (value ? kv.v_metadata_offset : kv.k_metadata_offset)
                                  : (value ? kv.packed_v_offset : kv.packed_k_offset);
      const char* plane_name = norm ? (value ? "norm_v" : "norm_k")
                                    : (value ? "packed_v" : "packed_k");
      bool wrote = false;
      uint64_t prefix_changed = 0;
      uint64_t append_changed = 0;
      uint64_t tail_changed = 0;
      for (uint32_t head = 0; head < kv.num_kv_heads; ++head) {
        const uint64_t base = plane + head * stride;
        const uint64_t begin = position * token_bytes;
        const uint64_t end = (position + rows) * token_bytes;
        for (uint32_t range = 0; range < 3; ++range) {
          const uint64_t start = range == 0 ? 0 : (range == 1 ? begin : end);
          const uint64_t limit = range == 0 ? begin : (range == 1 ? end : stride);
          uint64_t changed = 0;
          uint64_t first = 0;
          for (uint64_t byte = start; byte < limit; ++byte) {
            if (kv.allocation_base[base + byte] == before[base + byte]) continue;
            if (changed == 0) first = byte;
            ++changed;
          }
          if (range == 0) prefix_changed += changed;
          else if (range == 1) append_changed += changed;
          else tail_changed += changed;
          if (range != 1 && changed != 0) {
            std::printf("DECODER_LAYER_PROBE_DIFF stage=%s plane=%s layer=0 head=%u "
                        "range=%s token=%llu byte_in_token=%llu allocation_byte=%llu "
                        "old=%u new=%u changed_bytes=%llu\n",
                        stage, plane_name, head, range == 0 ? "committed_prefix" : "unused_tail",
                        static_cast<unsigned long long>(first / token_bytes),
                        static_cast<unsigned long long>(first % token_bytes),
                        static_cast<unsigned long long>(base + first),
                        static_cast<unsigned>(before[base + first]),
                        static_cast<unsigned>(kv.allocation_base[base + first]),
                        static_cast<unsigned long long>(changed));
            valid = false;
          }
        }
      }
      const uint64_t layer_stride = norm ? kv.metadata_layer_stride : kv.packed_layer_stride;
      for (uint32_t other = 1; other < kv.num_layers; ++other) {
        const uint64_t base = plane + other * layer_stride;
        for (uint64_t byte = 0; byte < layer_stride; ++byte) {
          if (kv.allocation_base[base + byte] == before[base + byte]) continue;
          std::printf("DECODER_LAYER_PROBE_DIFF stage=%s plane=%s layer=%u "
                      "range=other_layer byte=%llu old=%u new=%u\n",
                      stage, plane_name, other, static_cast<unsigned long long>(byte),
                      static_cast<unsigned>(before[base + byte]),
                      static_cast<unsigned>(kv.allocation_base[base + byte]));
          valid = false;
          break;
        }
      }
      wrote = append_changed != 0;
      std::printf("DECODER_LAYER_PROBE_STATE stage=%s plane=%s position=%u rows=%u "
                  "prefix_changed_bytes=%llu append_changed_bytes=%llu tail_changed_bytes=%llu\n",
                  stage, plane_name, position, rows,
                  static_cast<unsigned long long>(prefix_changed),
                  static_cast<unsigned long long>(append_changed),
                  static_cast<unsigned long long>(tail_changed));
      if (!wrote) valid = false;
    }
  }
  std::fflush(stdout);
  return valid;
}

int run(const std::map<std::string, std::string>& args) {
  const uint32_t rows = static_cast<uint32_t>(std::stoul(args.at("rows")));
  const uint32_t hidden = static_cast<uint32_t>(std::stoul(args.at("hidden-size")));
  const uint32_t intermediate = static_cast<uint32_t>(std::stoul(args.at("intermediate-size")));
  const uint32_t qheads = static_cast<uint32_t>(std::stoul(args.at("query-heads")));
  const uint32_t kvheads = static_cast<uint32_t>(std::stoul(args.at("kv-heads")));
  const uint32_t capacity = static_cast<uint32_t>(std::stoul(args.at("capacity")));
  const uint32_t cache_layers = static_cast<uint32_t>(std::stoul(args.at("cache-layers")));
  const uint32_t plane_alignment = static_cast<uint32_t>(std::stoul(args.at("plane-alignment")));
  const uint32_t prepare_layers = static_cast<uint32_t>(std::stoul(args.at("prepare-layers")));
  require(args.at("prepare-only") == "0" || args.at("prepare-only") == "1",
          "--prepare-only must be 0 or 1");
  const bool prepare_only = args.at("prepare-only") == "1";
  require(rows != 0 && rows <= capacity / 2 && hidden != 0 && intermediate != 0 &&
              qheads != 0 && kvheads != 0 && cache_layers != 0 &&
              prepare_layers != 0 && prepare_layers <= cache_layers &&
              (prepare_only || prepare_layers == 1) &&
              (plane_alignment == 64 || plane_alignment == 128 || plane_alignment == 4096),
          "invalid probe geometry");
  Runtime runtime;
  runtime.configure(args);
  Buffer workspace_buffer(&runtime), kv_buffer(&runtime);
  const auto workspace = make_workspace(&workspace_buffer, rows, hidden, intermediate, qheads, kvheads);
  const auto kv = make_kv(&kv_buffer, kvheads, capacity, cache_layers, plane_alignment);
  std::printf("DECODER_LAYER_PROBE_LAYOUT cache_layers=%u plane_alignment=%u "
              "packed_k_offset=%llu norm_k_offset=%llu packed_v_offset=%llu norm_v_offset=%llu\n",
              cache_layers, plane_alignment,
              static_cast<unsigned long long>(kv.packed_k_offset),
              static_cast<unsigned long long>(kv.k_metadata_offset),
              static_cast<unsigned long long>(kv.packed_v_offset),
              static_cast<unsigned long long>(kv.v_metadata_offset));
  AdapterGuard guard;
  char error[1024]{};
  adapter_ok(tq_decoder_layer_htp_configure_shared(runtime.provider, runtime.backend,
               runtime.device, args.at("system").c_str(), error, sizeof(error)),
             "adapter configure", error);
  auto plan = args.at("decoder-execution-plan");
  if (plan == "decoder-layer-split")
    plan = "decoder-layer-separate-encode-attention";
  if (plan == "decoder-layer-fused" || plan == "decoder-layer")
    plan = "decoder-layer-fused-encode-attention";
  require(plan == "decoder-layer-separate-encode-attention" ||
              plan == "decoder-layer-fused-encode-attention",
          "invalid decoder execution plan");
  adapter_ok(tq_decoder_layer_htp_set_split(plan == "decoder-layer-separate-encode-attention" ? 1U : 0U),
             "adapter plan", error);
  std::printf("DECODER_LAYER_PROBE_PLAN name=%s\n", plan.c_str());
  adapter_ok(tq_decoder_layer_htp_prepare(args.at("contexts").c_str(), prepare_layers, rows,
               &workspace, &kv, error, sizeof(error)), "adapter prepare", error);
  if (prepare_only) {
    TqDecoderLayerCounters counts{};
    tq_decoder_layer_htp_counters(&counts);
    require(counts.contexts_loaded == (prepare_layers + 3) / 4 &&
                counts.graph_executes == 0 && counts.persistent_mem_registrations != 0 &&
                counts.invocation_mem_registrations == 0 &&
                counts.host_intermediate_copies == 0,
            "unexpected prepare-only adapter counts");
    std::printf("DECODER_LAYER_PROBE PREPARE_ONLY_PASS layers=%u contexts=%llu "
                "persistent_mem_registrations=%llu graph_executes=0\n",
                prepare_layers, static_cast<unsigned long long>(counts.contexts_loaded),
                static_cast<unsigned long long>(counts.persistent_mem_registrations));
    std::fflush(stdout);
    return 0;
  }
  const auto hidden_input = read_file(args.at("hidden"), workspace.hidden_a.bytes);
  const std::vector<uint8_t> pristine(kv_buffer.data, kv_buffer.data + kv_buffer.bytes);
  std::memcpy(workspace.hidden_a.data, hidden_input.data(), hidden_input.size());
  adapter_ok(tq_decoder_layer_htp_execute(rows, 0, 0, rows, error, sizeof(error)),
             "first chunk", error);
  if (args.count("reference-hidden") != 0) {
    const auto reference = read_file(args.at("reference-hidden"), workspace.hidden_b.bytes);
    require(std::memcmp(workspace.hidden_b.data, reference.data(), reference.size()) == 0,
            "first chunk hidden output differs from independent reference");
    std::printf("DECODER_LAYER_PROBE first_hidden=BYTE_EXACT_REFERENCE\n");
  }
  for (const char* name : {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}) {
    TqDecoderResidentTensor tensor{};
    if (tq_decoder_layer_htp_output(0, name, &tensor, error, sizeof(error)) != TQ_STATUS_OK) continue;
    const auto* data = reinterpret_cast<const uint16_t*>(tensor.data);
    uint64_t nonzero = 0;
    for (uint64_t i = 0; i < tensor.element_count; ++i) {
      require((data[i] & UINT16_C(0x7c00)) != UINT16_C(0x7c00),
              std::string("nonfinite projection: ") + name);
      if ((data[i] & UINT16_C(0x7fff)) != 0) ++nonzero;
    }
    require(nonzero != 0, std::string("all-zero projection: ") + name);
    std::printf("DECODER_LAYER_PROBE projection=%s finite=1 nonzero=%llu\n",
                name, static_cast<unsigned long long>(nonzero));
  }
  const bool first_state_valid = check_outside_append(kv, pristine, 0, rows, "first_chunk");
  // The application commits only after the successful layer output was checked.
  // Keep the second chunk uncommitted to exercise permitted slot replay below.
  std::memcpy(kv.sequence_metadata, &rows, sizeof(rows));
  const uint64_t generation = 1;
  std::memcpy(kv.sequence_metadata + 8, &generation, sizeof(generation));
  const std::vector<uint8_t> first(kv_buffer.data, kv_buffer.data + kv_buffer.bytes);
  require(tq_decoder_layer_htp_execute(rows, 0, 0, rows, error, sizeof(error)) != TQ_STATUS_OK,
          "an already committed position was accepted");
  require(std::memcmp(first.data(), kv_buffer.data, first.size()) == 0,
          "rejected committed-position invocation changed KV bytes");
  std::memcpy(workspace.hidden_a.data, hidden_input.data(), hidden_input.size());
  adapter_ok(tq_decoder_layer_htp_execute(rows, 0, rows, rows * 2, error, sizeof(error)),
             "second chunk", error);
  const bool second_state_valid = check_outside_append(kv, first, rows, rows, "second_chunk");
  const std::vector<uint8_t> second(kv_buffer.data, kv_buffer.data + kv_buffer.bytes);
  const std::vector<uint8_t> second_hidden(workspace.hidden_b.data,
                                           workspace.hidden_b.data + workspace.hidden_b.bytes);
  const auto* values = reinterpret_cast<const float*>(workspace.hidden_b.data);
  for (uint64_t i = 0; i < workspace.hidden_b.element_count; ++i)
    require(std::isfinite(values[i]), "second chunk hidden output is nonfinite");
  require(tq_decoder_layer_htp_execute(rows, 0, capacity, capacity, error, sizeof(error)) != TQ_STATUS_OK,
          "out-of-capacity invocation was accepted");
  require(std::memcmp(second.data(), kv_buffer.data, second.size()) == 0,
          "rejected invocation changed KV bytes");
  std::memcpy(workspace.hidden_a.data, hidden_input.data(), hidden_input.size());
  adapter_ok(tq_decoder_layer_htp_execute(rows, 0, rows, rows * 2, error, sizeof(error)),
             "retry second chunk", error);
  require(std::memcmp(second.data(), kv_buffer.data, second.size()) == 0 &&
              std::memcmp(second_hidden.data(), workspace.hidden_b.data, second_hidden.size()) == 0,
          "second chunk replay differs from first execution");
  TqDecoderLayerCounters counts{};
  tq_decoder_layer_htp_counters(&counts);
  require(counts.graph_executes == 3 && counts.invocation_mem_registrations == 0 &&
              counts.host_intermediate_copies == 0, "unexpected adapter execute/copy counts");
  require(first_state_valid && second_state_valid,
          "KV state preservation failed; see DECODER_LAYER_PROBE_DIFF diagnostics");
  std::printf("DECODER_LAYER_PROBE PASS positions=0,%u previous_slots_unchanged=1 "
              "tail_unchanged=1 metadata_unchanged=1 replay=BYTE_EXACT "
              "rejected_capacity_unchanged=1 committed_write_rejected=1 graph_executes=%llu "
              "persistent_mem_registrations=%llu validation_snapshots=1\n",
              rows, static_cast<unsigned long long>(counts.graph_executes),
              static_cast<unsigned long long>(counts.persistent_mem_registrations));
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> args = {
        {"backend", "libQnnHtp.so"}, {"system", "libQnnSystem.so"},
        {"rows", "128"}, {"hidden-size", "2560"}, {"intermediate-size", "9728"},
        {"query-heads", "32"}, {"kv-heads", "8"}, {"capacity", "1024"},
        {"cache-layers", "36"}, {"plane-alignment", "64"},
        {"decoder-execution-plan", "decoder-layer-fused-encode-attention"},
        {"prepare-layers", "1"}, {"prepare-only", "0"}};
    require(argc % 2 == 1,
            "usage: --contexts DIR --arm SO --v81 SO [--hidden F32 --reference-hidden F32] "
            "[--prepare-layers N --prepare-only 1]");
    for (int i = 1; i < argc; i += 2) {
      const std::string key = argv[i];
      require(key.rfind("--", 0) == 0, "option must start with --");
      args[key.substr(2)] = argv[i + 1];
    }
    for (const char* key : {"contexts", "arm", "v81"})
      require(args.count(key) != 0, std::string("missing --") + key);
    require(args.at("prepare-only") == "1" || args.count("hidden") != 0,
            "missing --hidden for execute probe");
    return run(args);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "DECODER_LAYER_PROBE FAIL %s\n", error.what());
    return 1;
  }
}
