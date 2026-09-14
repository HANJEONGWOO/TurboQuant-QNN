// Copyright (c) 2026.
//
// Canonical TurboQuant full-model Android runner for the supported Qwen3 baselines. The process keeps every
// offline-prepared QNN context binary file-backed and every CPU-side model
// constant alive, creates the HTP backend/device exactly once, retrieves all
// graph handles, and interleaves native HTP linears with the selected CPU or
// fused-HTP attention implementation.
//
// The runner deliberately consumes native QNN uFxp16 tensors.  It does not use
// qnn-net-run, temporary tensor files, a host process, or a host fallback.

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "QnnInterface.h"
#include "QnnMem.h"
#include "QnnProperty.h"
#include "HTP/QnnHtpMem.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"
#include "../tq_decoder_resident_api.h"
#include "../tq_decoder_layer_api.h"
#include "../tq_graph_residency.h"
#include "../tq_mem_registration.h"
#include "../tq_kv_append_slots_api.h"
#include "../tq_encode_append_attention_slots.h"
#include "../turboquant_custom_op_api.h"
#include "benchmark_metrics.h"

namespace {

std::unique_ptr<tqbench::Metrics> benchmark_metrics;

constexpr std::array<char, 8> kCacheMagic = {'T', 'Q', 'K', 'V', 'D', 'V', '2', '\0'};
constexpr std::array<char, 8> kFp16CacheMagic = {'F', '1', '6', 'K', 'V', 'D', '1', '\0'};
constexpr uint32_t kCacheVersion = 2;
constexpr uint32_t kFp16CacheVersion = 1;
constexpr uint32_t kCacheHeaderBytes = 256;
constexpr uint32_t kLayerStateBytes = 64;
constexpr uint32_t kCacheAlignment = 64;
constexpr uint32_t kCacheFlags = 0x3;
constexpr uint32_t kQnnUfixedPoint16 = 0x0416;
constexpr uint32_t kQnnFloat16 = 0x0216;
constexpr uint32_t kProjectionLayoutBshd = 1;
constexpr uint32_t kCacheLayoutLhtc = 2;
constexpr uint32_t kCacheLayoutLhtd = 3;
constexpr char kExpectedKvAttentionAbi[] = TQ_CUSTOM_OP_ABI_ID;
constexpr char kExpectedActivationTransportAbi[] = "a16_per_row_absmax_v1";
constexpr char kExpectedFp16ActivationTransportAbi[] = "fp16_ieee_direct_v1";
constexpr float kExpectedActivationNormalizedAbsmax = 1.0f;
constexpr float kExpectedActivationRangeGuard = 2.0f;
constexpr size_t kExpectedLayers = 28;
constexpr size_t kExpectedHiddenSize = 2048;
constexpr size_t kExpectedIntermediateSize = 6144;
constexpr size_t kExpectedQueryHeads = 16;
constexpr size_t kExpected4BLayers = 36;
constexpr size_t kExpected4BHiddenSize = 2560;
constexpr size_t kExpected4BIntermediateSize = 9728;
constexpr size_t kExpected4BQueryHeads = 32;
constexpr size_t kExpectedKvHeads = 8;
constexpr size_t kExpectedHeadDim = 128;
constexpr size_t kExpectedVocabSize = 151936;
constexpr size_t kExpectedPrefillTokens = 16;
constexpr size_t kExpectedDecodeSteps = 2;
// Op-local HTP-vs-CPU parity gates for one attention invocation.  These are
// deliberately distinct from the much looser end-to-end smoke thresholds,
// which include error propagated through later decoder layers.
constexpr double kAttentionShadowMaxRelativeRms = 2.0e-4;
constexpr double kAttentionShadowMinCosine = 0.999999;
constexpr double kAttentionShadowMaxNormalizedMaxAbs = 5.0e-5;
// The quality-comparison profile executes eight static M=128 graphs.  Its
// eighth input block includes token 1023 so every QNN invocation has the same
// shape; only that block's final causal logit lacks a target and is unscored.
constexpr char kChunkPplExecutionProfile[] = "chunk_ppl_128";
constexpr size_t kChunkPplTokens = 128;
constexpr size_t kChunkPplInputTokens = 1024;
constexpr size_t kChunkPplTargetTokens = 1023;
constexpr size_t kChunkPplSteps = 8;
constexpr size_t kLinearsPerLayer = 7;
constexpr size_t kLayersPerContext = 4;
constexpr size_t kPageBytes = 4096;
// Nonzero enables QNN graph switching; this is NOT a 512 MiB resident cache.
constexpr uint64_t kContextMemoryLimitMb = 512;

constexpr size_t expected_context_count(size_t layers) {
  return (layers + kLayersPerContext - 1) / kLayersPerContext + 1;
}

using CliArgs = std::unordered_map<std::string, std::string>;
using PerformanceClock = std::chrono::steady_clock;
using PerformanceTimePoint = PerformanceClock::time_point;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

size_t checked_mul(size_t left, size_t right, const std::string& what) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
    fail(what + " exceeds the addressable size range");
  }
  return left * right;
}

size_t checked_product(std::initializer_list<size_t> values, const std::string& what) {
  size_t result = 1;
  for (const size_t value : values) result = checked_mul(result, value, what);
  return result;
}

uint64_t checked_add_u64(uint64_t left, uint64_t right, const std::string& what) {
  if (right > std::numeric_limits<uint64_t>::max() - left) {
    fail(what + " exceeds the uint64 range");
  }
  return left + right;
}

uint64_t checked_mul_u64(uint64_t left, uint64_t right, const std::string& what) {
  if (left != 0 && right > std::numeric_limits<uint64_t>::max() / left) {
    fail(what + " exceeds the uint64 range");
  }
  return left * right;
}

uint64_t elapsed_ns(PerformanceTimePoint started, PerformanceTimePoint finished,
                    const std::string& what) {
  const auto count =
      std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
  if (count < 0) fail(what + " duration is negative");
  return static_cast<uint64_t>(count);
}

uint64_t checked_difference_u64(uint64_t after, uint64_t before,
                                const std::string& what) {
  if (after < before) fail(what + " counter moved backwards");
  return after - before;
}

uint64_t align_up_u64(uint64_t value, uint64_t alignment, const std::string& what) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    fail("invalid alignment for " + what);
  }
  return checked_add_u64(value, alignment - 1, what) & ~(alignment - 1);
}

std::string trim(const std::string& input) {
  const size_t first = input.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const size_t last = input.find_last_not_of(" \t\r\n");
  return input.substr(first, last - first + 1);
}

std::string parent_directory(const std::string& path) {
  const size_t separator = path.find_last_of('/');
  if (separator == std::string::npos) return ".";
  if (separator == 0) return "/";
  return path.substr(0, separator);
}

std::string relative_path(const std::string& root, const std::string& value,
                          const std::string& key) {
  if (value.empty() || value.front() == '/') {
    fail(key + " must be a non-empty stage-root-relative path");
  }
  for (const char character : value) {
    const bool safe = (character >= 'a' && character <= 'z') ||
                      (character >= 'A' && character <= 'Z') ||
                      (character >= '0' && character <= '9') || character == '.' ||
                      character == '_' || character == '-' || character == '/';
    if (!safe) fail(key + " contains a character outside the safe path alphabet");
  }
  std::istringstream components(value);
  std::string component;
  while (std::getline(components, component, '/')) {
    if (component.empty() || component == "." || component == "..") {
      fail(key + " contains an unsafe path component");
    }
  }
  return root == "/" ? root + value : root + "/" + value;
}

std::string safe_input_path(const std::string& root, const std::string& value,
                            const std::string& key) {
  if (value.empty()) fail(key + " must not be empty");
  const std::string candidate = value.front() == '/' ? value
                                                      : relative_path(root, value, key);
  char* const resolved_root_raw = realpath(root.c_str(), nullptr);
  if (resolved_root_raw == nullptr) {
    fail("cannot resolve stage root for " + key + ": " + std::strerror(errno));
  }
  const std::string resolved_root(resolved_root_raw);
  std::free(resolved_root_raw);
  char* const resolved_value_raw = realpath(candidate.c_str(), nullptr);
  if (resolved_value_raw == nullptr) {
    fail("cannot resolve " + key + ": " + std::strerror(errno));
  }
  const std::string resolved_value(resolved_value_raw);
  std::free(resolved_value_raw);
  const std::string prefix = resolved_root == "/" ? resolved_root : resolved_root + "/";
  if (resolved_value.rfind(prefix, 0) != 0 || resolved_value.size() == prefix.size()) {
    fail(key + " absolute path must remain under the stage root");
  }
  const std::string relative = resolved_value.substr(prefix.size());
  (void)relative_path(resolved_root, relative, key);
  struct stat status {};
  if (lstat(candidate.c_str(), &status) != 0 || !S_ISREG(status.st_mode) ||
      S_ISLNK(status.st_mode)) {
    fail(key + " absolute path must name a regular, non-symlink file");
  }
  return resolved_value;
}

std::string stage_relative_input(const std::string& root, const std::string& value,
                                 const std::string& key) {
  if (value.empty() || value.front() != '/') return value;
  char* const resolved_root_raw = realpath(root.c_str(), nullptr);
  if (resolved_root_raw == nullptr) {
    fail("cannot resolve stage root for " + key + ": " + std::strerror(errno));
  }
  const std::string resolved_root(resolved_root_raw);
  std::free(resolved_root_raw);
  const std::string prefix = resolved_root == "/" ? resolved_root : resolved_root + "/";
  if (value.rfind(prefix, 0) != 0 || value.size() == prefix.size()) {
    fail(key + " resolved path is not under the stage root");
  }
  return value.substr(prefix.size());
}

void ensure_directory_tree(const std::string& root, const std::string& relative,
                           const std::string& key) {
  (void)relative_path(root, relative, key);
  std::istringstream components(relative);
  std::string component;
  std::string current = root;
  while (std::getline(components, component, '/')) {
    current = current == "/" ? current + component : current + "/" + component;
    if (mkdir(current.c_str(), 0700) != 0 && errno != EEXIST) {
      fail("cannot create directory " + current + ": " + std::strerror(errno));
    }
    struct stat status {};
    if (lstat(current.c_str(), &status) != 0 || !S_ISDIR(status.st_mode) ||
        S_ISLNK(status.st_mode)) {
      fail(key + " contains a non-directory or symlink component");
    }
  }
}

CliArgs parse_cli(int argc, char** argv) {
  CliArgs result;
  for (int index = 1; index < argc; index += 2) {
    const std::string key = argv[index];
    if (key.rfind("--", 0) != 0 || index + 1 >= argc) {
      fail("arguments must be --name value pairs");
    }
    const auto inserted = result.emplace(key.substr(2), argv[index + 1]);
    if (!inserted.second) fail("duplicate CLI argument --" + key.substr(2));
  }
  return result;
}

const std::string& require_cli(const CliArgs& args, const std::string& name) {
  const auto found = args.find(name);
  if (found == args.end()) fail("missing --" + name);
  return found->second;
}

class Plan {
 public:
  explicit Plan(const std::string& path) : path_(path), root_(parent_directory(path)) {
    std::ifstream stream(path);
    if (!stream) fail("cannot open plan " + path + ": " + std::strerror(errno));
    std::string line;
    size_t line_number = 0;
    while (std::getline(stream, line)) {
      ++line_number;
      line = trim(line);
      if (line.empty() || line.front() == '#') continue;
      const size_t separator = line.find('=');
      if (separator == std::string::npos || separator == 0) {
        fail(path + ":" + std::to_string(line_number) + " is not key=value");
      }
      const std::string key = trim(line.substr(0, separator));
      const std::string value = trim(line.substr(separator + 1));
      if (key.empty() || value.empty()) {
        fail(path + ":" + std::to_string(line_number) + " has an empty key/value");
      }
      if (!values_.emplace(key, value).second) {
        fail(path + ": duplicate key " + key);
      }
    }
    if (!stream.eof()) fail("failed reading plan " + path);
  }

  const std::string& get(const std::string& key) const {
    const auto found = values_.find(key);
    if (found == values_.end()) fail("plan is missing " + key);
    return found->second;
  }

  bool has(const std::string& key) const { return values_.find(key) != values_.end(); }

  size_t size_value(const std::string& key) const {
    const std::string& text = get(key);
    if (text.empty() || text.front() == '-') fail(key + " must be non-negative");
    size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed);
    if (consumed != text.size() || value > std::numeric_limits<size_t>::max()) {
      fail("invalid size value for " + key + ": " + text);
    }
    return static_cast<size_t>(value);
  }

  int32_t int32_value(const std::string& key) const {
    const std::string& text = get(key);
    size_t consumed = 0;
    const long long value = std::stoll(text, &consumed);
    if (consumed != text.size() || value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
      fail("invalid int32 value for " + key + ": " + text);
    }
    return static_cast<int32_t>(value);
  }

  float float_value(const std::string& key) const {
    const std::string& text = get(key);
    size_t consumed = 0;
    const float value = std::stof(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value)) {
      fail("invalid finite float for " + key + ": " + text);
    }
    return value;
  }

  std::string file(const std::string& key) const { return relative_path(root_, get(key), key); }
  const std::string& root() const { return root_; }

 private:
  std::string path_;
  std::string root_;
  std::unordered_map<std::string, std::string> values_;
};

std::vector<uint8_t> read_all_bytes(const std::string& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) fail("cannot open " + path + ": " + std::strerror(errno));
  const std::streamoff end = stream.tellg();
  if (end <= 0 || static_cast<uint64_t>(end) > std::numeric_limits<size_t>::max()) {
    fail(path + " is empty or too large");
  }
  const size_t bytes = static_cast<size_t>(end);
  if (bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    fail(path + " exceeds the stream size range");
  }
  std::vector<uint8_t> result(bytes);
  stream.seekg(0);
  stream.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(bytes));
  if (!stream) fail("failed reading " + path);
  return result;
}

template <typename T>
std::vector<T> read_exact(const std::string& path, size_t count) {
  const size_t expected = checked_mul(count, sizeof(T), path + " bytes");
  std::vector<uint8_t> bytes = read_all_bytes(path);
  if (bytes.size() != expected) {
    fail(path + " has " + std::to_string(bytes.size()) + " bytes; expected " +
         std::to_string(expected));
  }
  std::vector<T> result(count);
  std::memcpy(result.data(), bytes.data(), bytes.size());
  return result;
}

void write_f32(const std::string& path, const std::vector<float>& values) {
  const size_t bytes = checked_mul(values.size(), sizeof(float), path + " bytes");
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) fail("cannot create " + path + ": " + std::strerror(errno));
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(bytes));
  if (!stream) fail("failed writing " + path);
}

void write_i32(const std::string& path, const std::vector<int32_t>& values) {
  const size_t bytes = checked_mul(values.size(), sizeof(int32_t), path + " bytes");
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) fail("cannot create " + path + ": " + std::strerror(errno));
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(bytes));
  if (!stream) fail("failed writing " + path);
}

std::vector<int32_t> read_i32_file(const std::string& path) {
  const std::vector<uint8_t> bytes = read_all_bytes(path);
  if (bytes.size() % sizeof(int32_t) != 0) {
    fail(path + " byte size is not divisible by four");
  }
  std::vector<int32_t> result(bytes.size() / sizeof(int32_t));
  std::memcpy(result.data(), bytes.data(), bytes.size());
  return result;
}

bool all_finite(const std::vector<float>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](float value) { return std::isfinite(value); });
}

uint64_t checksum_floats(const std::vector<float>& values) {
  uint64_t checksum = UINT64_C(1469598103934665603);
  for (const float value : values) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    for (size_t byte = 0; byte < sizeof(bits); ++byte) {
      checksum ^= static_cast<uint8_t>(bits >> (byte * 8));
      checksum *= UINT64_C(1099511628211);
    }
  }
  return checksum;
}

uint64_t touch_bytes(const uint8_t* data, size_t bytes) {
  uint64_t checksum = 0;
  for (size_t offset = 0; offset < bytes; offset += kPageBytes) checksum += data[offset];
  if (bytes != 0) checksum += data[bytes - 1];
  return checksum;
}

template <typename T>
uint64_t touch_vector(const std::vector<T>& values) {
  return touch_bytes(reinterpret_cast<const uint8_t*>(values.data()),
                     checked_mul(values.size(), sizeof(T), "resident vector"));
}

struct ProcessMemory {
  uint64_t vm_size_kb = 0;
  uint64_t vm_rss_kb = 0;
  uint64_t vm_hwm_kb = 0;
};

ProcessMemory process_memory() {
  std::ifstream stream("/proc/self/status");
  if (!stream) fail("cannot read /proc/self/status");
  ProcessMemory result;
  std::string line;
  while (std::getline(stream, line)) {
    std::istringstream fields(line);
    std::string name;
    uint64_t value = 0;
    fields >> name >> value;
    if (name == "VmSize:") result.vm_size_kb = value;
    if (name == "VmRSS:") result.vm_rss_kb = value;
    if (name == "VmHWM:") result.vm_hwm_kb = value;
  }
  return result;
}

void log_memory(const std::string& phase) {
  const ProcessMemory memory = process_memory();
  std::cout << "FULL_MODEL_RSS phase=" << phase << " vm_size_kb=" << memory.vm_size_kb
            << " rss_kb=" << memory.vm_rss_kb << " hwm_kb=" << memory.vm_hwm_kb
            << " pid=" << getpid() << '\n';
}

float bfloat16_to_float(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

uint16_t float_to_half(float value) {
  static_assert(sizeof(_Float16) == sizeof(uint16_t));
  const _Float16 half = static_cast<_Float16>(value);
  uint16_t result = 0;
  std::memcpy(&result, &half, sizeof(result));
  return result;
}

float half_to_float(uint16_t value) {
  _Float16 half = 0;
  std::memcpy(&half, &value, sizeof(value));
  return static_cast<float>(half);
}

void rmsnorm(const std::vector<float>& input, const std::vector<float>& weight,
             size_t rows, size_t dimension, float epsilon, std::vector<float>* output) {
  const size_t count = checked_product({rows, dimension}, "RMSNorm tensor");
  if (input.size() != count || weight.size() != dimension) fail("RMSNorm shape mismatch");
  output->resize(count);
  for (size_t row = 0; row < rows; ++row) {
    const size_t base = row * dimension;
    float sum = 0.0f;
    for (size_t channel = 0; channel < dimension; ++channel) {
      const float value = input[base + channel];
      sum += value * value;
    }
    const float inverse = 1.0f / std::sqrt(sum / static_cast<float>(dimension) + epsilon);
    for (size_t channel = 0; channel < dimension; ++channel) {
      (*output)[base + channel] = input[base + channel] * inverse * weight[channel];
    }
  }
}

void add_in_place(std::vector<float>* target, const std::vector<float>& branch) {
  if (target->size() != branch.size()) fail("residual add shape mismatch");
  for (size_t index = 0; index < target->size(); ++index) (*target)[index] += branch[index];
}

std::vector<float> silu_multiply(const std::vector<float>& gate,
                                 const std::vector<float>& up) {
  if (gate.size() != up.size()) fail("SiLU multiply shape mismatch");
  std::vector<float> output(gate.size());
  for (size_t index = 0; index < gate.size(); ++index) {
    const float value = gate[index];
    output[index] = (value / (1.0f + std::exp(-value))) * up[index];
  }
  return output;
}

void fwht(std::vector<float>* values) {
  const size_t dimension = values->size();
  if (dimension == 0 || (dimension & (dimension - 1)) != 0) {
    fail("FWHT dimension must be a positive power of two");
  }
  for (size_t half = 1; half < dimension; half *= 2) {
    for (size_t block = 0; block < dimension; block += 2 * half) {
      for (size_t offset = 0; offset < half; ++offset) {
        const float left = (*values)[block + offset];
        const float right = (*values)[block + half + offset];
        (*values)[block + offset] = left + right;
        (*values)[block + half + offset] = left - right;
      }
    }
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(dimension));
  for (float& value : *values) value *= scale;
}

struct Rotation {
  std::vector<float> signs_in;
  std::vector<float> signs_out;
};

#pragma pack(push, 1)
struct CacheHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint32_t alignment;
  uint32_t flags;
  uint32_t batch_size;
  uint32_t num_layers;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t max_tokens;
  uint32_t packed_width;
  uint32_t projection_dtype;
  uint32_t norm_dtype;
  uint32_t index_bits;
  uint32_t projection_layout;
  uint32_t cache_layout;
  uint32_t reserved0;
  uint64_t layer_state_offset;
  uint64_t key_indices_offset;
  uint64_t key_norms_offset;
  uint64_t value_indices_offset;
  uint64_t value_norms_offset;
  uint64_t index_head_stride;
  uint64_t index_layer_stride;
  uint64_t norm_head_stride;
  uint64_t norm_layer_stride;
  uint64_t total_bytes;
  uint64_t generation;
  uint8_t abi_id[32];
  uint8_t reserved[64];
};

struct LayerState {
  uint32_t committed_tokens;
  uint32_t reserved0;
  uint64_t generation;
  uint8_t reserved[48];
};
#pragma pack(pop)

static_assert(sizeof(CacheHeader) == kCacheHeaderBytes);
static_assert(sizeof(LayerState) == kLayerStateBytes);

struct CacheGeometry {
  uint64_t layer_state_offset = 0;
  uint64_t key_indices_offset = 0;
  uint64_t key_norms_offset = 0;
  uint64_t value_indices_offset = 0;
  uint64_t value_norms_offset = 0;
  uint64_t index_head_stride = 0;
  uint64_t index_layer_stride = 0;
  uint64_t norm_head_stride = 0;
  uint64_t norm_layer_stride = 0;
  uint64_t total_bytes = 0;
};

CacheGeometry cache_geometry(uint32_t layers, uint32_t heads, uint32_t head_dim,
                             uint32_t max_tokens) {
  const uint64_t packed_width = head_dim / 2;
  CacheGeometry result;
  result.layer_state_offset = kCacheHeaderBytes;
  result.index_head_stride = align_up_u64(
      checked_mul_u64(max_tokens, packed_width, "index head stride"), kCacheAlignment,
      "index head stride");
  result.index_layer_stride = checked_mul_u64(heads, result.index_head_stride,
                                               "index layer stride");
  result.norm_head_stride = align_up_u64(
      checked_mul_u64(max_tokens, sizeof(uint16_t), "norm head stride"), kCacheAlignment,
      "norm head stride");
  result.norm_layer_stride = checked_mul_u64(heads, result.norm_head_stride,
                                              "norm layer stride");
  result.key_indices_offset = align_up_u64(
      checked_add_u64(result.layer_state_offset,
                      checked_mul_u64(layers, kLayerStateBytes, "layer states"),
                      "key indices offset"),
      kCacheAlignment, "key indices offset");
  result.key_norms_offset = align_up_u64(
      checked_add_u64(result.key_indices_offset,
                      checked_mul_u64(layers, result.index_layer_stride, "key indices"),
                      "key norms offset"),
      kCacheAlignment, "key norms offset");
  result.value_indices_offset = align_up_u64(
      checked_add_u64(result.key_norms_offset,
                      checked_mul_u64(layers, result.norm_layer_stride, "key norms"),
                      "value indices offset"),
      kCacheAlignment, "value indices offset");
  result.value_norms_offset = align_up_u64(
      checked_add_u64(result.value_indices_offset,
                      checked_mul_u64(layers, result.index_layer_stride, "value indices"),
                      "value norms offset"),
      kCacheAlignment, "value norms offset");
  result.total_bytes = align_up_u64(
      checked_add_u64(result.value_norms_offset,
                      checked_mul_u64(layers, result.norm_layer_stride, "value norms"),
                      "cache size"),
      kCacheAlignment, "cache size");
  return result;
}

CacheGeometry fp16_cache_geometry(uint32_t layers, uint32_t heads, uint32_t head_dim,
                                  uint32_t max_tokens) {
  CacheGeometry result;
  result.layer_state_offset = kCacheHeaderBytes;
  const uint64_t vector_bytes = checked_mul_u64(head_dim, sizeof(uint16_t),
                                                 "FP16 cache vector bytes");
  result.index_head_stride = align_up_u64(
      checked_mul_u64(max_tokens, vector_bytes, "FP16 cache head stride"),
      kCacheAlignment, "FP16 cache head stride");
  result.index_layer_stride = checked_mul_u64(
      heads, result.index_head_stride, "FP16 cache layer stride");
  result.key_indices_offset = align_up_u64(
      checked_add_u64(result.layer_state_offset,
                      checked_mul_u64(layers, kLayerStateBytes, "FP16 layer states"),
                      "FP16 key offset"),
      kCacheAlignment, "FP16 key offset");
  result.value_indices_offset = align_up_u64(
      checked_add_u64(result.key_indices_offset,
                      checked_mul_u64(layers, result.index_layer_stride,
                                      "FP16 key plane"),
                      "FP16 value offset"),
      kCacheAlignment, "FP16 value offset");
  result.total_bytes = align_up_u64(
      checked_add_u64(result.value_indices_offset,
                      checked_mul_u64(layers, result.index_layer_stride,
                                      "FP16 value plane"),
                      "FP16 cache size"),
      kCacheAlignment, "FP16 cache size");
  return result;
}

uint8_t hex_nibble(char value) {
  if (value >= '0' && value <= '9') return static_cast<uint8_t>(value - '0');
  if (value >= 'a' && value <= 'f') return static_cast<uint8_t>(value - 'a' + 10);
  if (value >= 'A' && value <= 'F') return static_cast<uint8_t>(value - 'A' + 10);
  fail("cache.abi_id must contain 64 hexadecimal characters");
}

std::array<uint8_t, 32> parse_abi_id(const std::string& text) {
  if (text.size() != 64) fail("cache.abi_id must contain 64 hexadecimal characters");
  std::array<uint8_t, 32> result{};
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<uint8_t>((hex_nibble(text[index * 2]) << 4) |
                                         hex_nibble(text[index * 2 + 1]));
  }
  return result;
}

// ---- rpcmem/ION backing for the application-owned KV allocation -------------
// The HTP KV-append adapter registers the allocation with QnnMem via
// QnnMemHtp_Descriptor_t{QNN_HTP_MEM_SHARED_BUFFER, fd, offset}, which requires
// rpcmem/ION memory; a file-backed mmap has no rpcmem fd and is rejected.  The
// helpers below are self-contained (dlopen at first use) so every build of this
// translation unit compiles without libcdsprpc present; requesting rpcmem
// backing on a host without it fails closed.
enum class KvBacking { kFile, kRpcmem };

using KvRpcAllocFn = void* (*)(int, uint32_t, int);
using KvRpcFreeFn = void (*)(void*);
using KvRpcToFdFn = int (*)(void*);
constexpr int kKvRpcHeapSystem = 25;   // RPCMEM_HEAP_ID_SYSTEM
constexpr uint32_t kKvRpcFlags = 1;    // RPCMEM_DEFAULT_FLAGS

void* g_kv_rpc_library = nullptr;
KvRpcAllocFn g_kv_rpc_alloc = nullptr;
KvRpcFreeFn g_kv_rpc_free = nullptr;
KvRpcToFdFn g_kv_rpc_to_fd = nullptr;

bool ensure_kv_rpcmem() {
  if (g_kv_rpc_library == nullptr) {
    g_kv_rpc_library = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (g_kv_rpc_library == nullptr) return false;
    g_kv_rpc_alloc = reinterpret_cast<KvRpcAllocFn>(
        dlsym(g_kv_rpc_library, "rpcmem_alloc"));
    g_kv_rpc_free = reinterpret_cast<KvRpcFreeFn>(
        dlsym(g_kv_rpc_library, "rpcmem_free"));
    g_kv_rpc_to_fd = reinterpret_cast<KvRpcToFdFn>(
        dlsym(g_kv_rpc_library, "rpcmem_to_fd"));
  }
  return g_kv_rpc_alloc != nullptr && g_kv_rpc_free != nullptr &&
         g_kv_rpc_to_fd != nullptr;
}

// Post-run snapshot of an rpcmem-backed KV allocation.  This is explicitly a
// verification artifact written once after execution completes -- it is not
// runtime staging, and nothing reads it during the run.
void write_kv_snapshot(const std::string& path, const uint8_t* data,
                       size_t bytes) {
  const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                      0600);
  if (fd < 0) {
    fail("cannot create KV snapshot " + path + ": " + std::strerror(errno));
  }
  size_t written = 0;
  while (written < bytes) {
    const ssize_t chunk = write(fd, data + written, bytes - written);
    if (chunk < 0) {
      if (errno == EINTR) continue;
      const int write_error = errno;
      close(fd);
      fail("cannot write KV snapshot " + path + ": " +
           std::strerror(write_error));
    }
    written += static_cast<size_t>(chunk);
  }
  if (fsync(fd) != 0) {
    const int sync_error = errno;
    close(fd);
    fail("cannot persist KV snapshot " + path + ": " +
         std::strerror(sync_error));
  }
  if (close(fd) != 0) {
    fail("cannot close KV snapshot " + path + ": " + std::strerror(errno));
  }
}

int sync_mapping(void* address, size_t bytes, int flags) {
  int result = 0;
  do {
    result = msync(address, bytes, flags);
  } while (result != 0 && errno == EINTR);
  return result;
}

class MappedKvCache {
 public:
  MappedKvCache(const std::string& path, uint32_t layers, uint32_t heads, uint32_t head_dim,
                uint32_t max_tokens, const std::array<uint8_t, 32>& abi_id,
                KvBacking backing = KvBacking::kFile)
      : path_(path), geometry_(cache_geometry(layers, heads, head_dim, max_tokens)),
        backing_(backing) {
    const uint16_t endian_probe = 1;
    if (*reinterpret_cast<const uint8_t*>(&endian_probe) != 1) {
      fail("device KV ABI requires a little-endian CPU");
    }
    if (backing_ == KvBacking::kRpcmem) {
      // Application-owned rpcmem/ION allocation: same layout, same header and
      // sequence metadata, but registerable with the HTP via its rpcmem fd.
      // Always freshly created; durability is a post-run snapshot, not msync.
      if (!ensure_kv_rpcmem()) {
        fail("rpcmem KV backing requires libcdsprpc.so (rpcmem_alloc)");
      }
      if (geometry_.total_bytes >
          static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        fail("KV cache exceeds the rpcmem allocation limit");
      }
      bytes_ = static_cast<size_t>(geometry_.total_bytes);
      mapping_ = static_cast<uint8_t*>(g_kv_rpc_alloc(
          kKvRpcHeapSystem, kKvRpcFlags, static_cast<int>(bytes_)));
      if (mapping_ == nullptr) fail("rpcmem_alloc failed for the KV cache");
      try {
        if (reinterpret_cast<uintptr_t>(mapping_) % kCacheAlignment != 0) {
          fail("rpcmem KV base is not 64-byte aligned");
        }
        const int rpc_fd = g_kv_rpc_to_fd(mapping_);
        if (rpc_fd < 0) fail("rpcmem_to_fd failed for the KV cache");
        inode_ = static_cast<uint64_t>(rpc_fd);
        initialize(layers, heads, head_dim, max_tokens, abi_id);
        validate(layers, heads, head_dim, max_tokens, abi_id);
      } catch (...) {
        release();
        throw;
      }
      return;
    }
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ < 0) fail("cannot open cache " + path + ": " + std::strerror(errno));
    try {
      if (flock(fd_, LOCK_EX) != 0) fail("cannot lock cache " + path + ": " + std::strerror(errno));
      locked_ = true;
      struct stat status {};
      if (fstat(fd_, &status) != 0) fail("cannot stat cache " + path + ": " + std::strerror(errno));
      if (!S_ISREG(status.st_mode)) fail("device KV cache path is not a regular file");
      const bool created = status.st_size == 0;
      if (created) {
        if (geometry_.total_bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
          fail("cache is too large for off_t");
        }
        if (ftruncate(fd_, static_cast<off_t>(geometry_.total_bytes)) != 0) {
          fail("cannot allocate cache " + path + ": " + std::strerror(errno));
        }
        status.st_size = static_cast<off_t>(geometry_.total_bytes);
      }
      if (status.st_size < 0 || static_cast<uint64_t>(status.st_size) != geometry_.total_bytes) {
        fail("cache file size does not match the full-model KV ABI");
      }
      bytes_ = static_cast<size_t>(geometry_.total_bytes);
      mapping_ = static_cast<uint8_t*>(mmap(nullptr, bytes_, PROT_READ | PROT_WRITE,
                                            MAP_SHARED, fd_, 0));
      if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        fail("cannot mmap cache " + path + ": " + std::strerror(errno));
      }
      inode_ = static_cast<uint64_t>(status.st_ino);
      if (reinterpret_cast<uintptr_t>(mapping_) % kCacheAlignment != 0) {
        fail("cache mmap base is not 64-byte aligned");
      }
      if (created) initialize(layers, heads, head_dim, max_tokens, abi_id);
      validate(layers, heads, head_dim, max_tokens, abi_id);
    } catch (...) {
      release();
      throw;
    }
  }

  MappedKvCache(const MappedKvCache&) = delete;
  MappedKvCache& operator=(const MappedKvCache&) = delete;
  ~MappedKvCache() { release(); }

  uint32_t sequence(size_t layer) const { return state(layer)->committed_tokens; }
  uint64_t generation(size_t layer) const { return state(layer)->generation; }
  size_t packed_width() const { return header()->packed_width; }
  size_t head_dim() const { return header()->head_dim; }
  size_t capacity() const { return header()->max_tokens; }
  size_t bytes() const { return bytes_; }
  uint64_t inode() const { return inode_; }
  TqKvBufferDescriptor descriptor() {
    CacheHeader* const value = header();
    TqKvBufferDescriptor result{};
    result.struct_version = TQ_CUSTOM_OP_API_VERSION;
    result.encoding = TQ_KV_ENCODING_TURBOQUANT4;
    result.semantics = TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED;
    result.alignment = value->alignment;
    result.allocation_identity = inode_;
    result.allocation_base = mapping_;
    result.allocation_bytes = bytes_;
    result.header_metadata = reinterpret_cast<uint8_t*>(value);
    result.sequence_metadata = mapping_ + value->layer_state_offset;
    result.packed_k_buffer = mapping_ + value->key_indices_offset;
    result.packed_v_buffer = mapping_ + value->value_indices_offset;
    result.k_metadata = mapping_ + value->key_norms_offset;
    result.v_metadata = mapping_ + value->value_norms_offset;
    result.sequence_metadata_offset = value->layer_state_offset;
    result.packed_k_offset = value->key_indices_offset;
    result.packed_v_offset = value->value_indices_offset;
    result.k_metadata_offset = value->key_norms_offset;
    result.v_metadata_offset = value->value_norms_offset;
    result.packed_head_stride = value->index_head_stride;
    result.packed_layer_stride = value->index_layer_stride;
    result.metadata_head_stride = value->norm_head_stride;
    result.metadata_layer_stride = value->norm_layer_stride;
    result.packed_token_bytes = value->packed_width;
    result.metadata_token_bytes = sizeof(uint16_t);
    result.num_layers = value->num_layers;
    result.num_kv_heads = value->num_kv_heads;
    result.head_dim = value->head_dim;
    result.max_tokens = value->max_tokens;
    return result;
  }

  void flush() {
    if (backing_ == KvBacking::kRpcmem) return;   // durability is the snapshot
    if (sync_mapping(mapping_, bytes_, MS_SYNC) != 0) {
      fail("failed flushing full-model KV cache: " + std::string(std::strerror(errno)));
    }
  }

  KvBacking backing() const { return backing_; }
  const uint8_t* data() const { return mapping_; }

 private:
  CacheHeader* header() { return reinterpret_cast<CacheHeader*>(mapping_); }
  const CacheHeader* header() const { return reinterpret_cast<const CacheHeader*>(mapping_); }

  LayerState* state(size_t layer) {
    if (layer >= header()->num_layers) fail("KV layer is out of range");
    return reinterpret_cast<LayerState*>(mapping_ + header()->layer_state_offset) + layer;
  }

  const LayerState* state(size_t layer) const {
    return const_cast<MappedKvCache*>(this)->state(layer);
  }

  void initialize(uint32_t layers, uint32_t heads, uint32_t head_dim, uint32_t max_tokens,
                  const std::array<uint8_t, 32>& abi_id) {
    std::memset(mapping_, 0, bytes_);
    CacheHeader value{};
    std::memcpy(value.magic, kCacheMagic.data(), kCacheMagic.size());
    value.version = kCacheVersion;
    value.header_bytes = kCacheHeaderBytes;
    value.alignment = kCacheAlignment;
    value.flags = kCacheFlags;
    value.batch_size = 1;
    value.num_layers = layers;
    value.num_kv_heads = heads;
    value.head_dim = head_dim;
    value.max_tokens = max_tokens;
    value.packed_width = head_dim / 2;
    value.projection_dtype = kQnnUfixedPoint16;
    value.norm_dtype = kQnnFloat16;
    value.index_bits = 4;
    value.projection_layout = kProjectionLayoutBshd;
    value.cache_layout = kCacheLayoutLhtc;
    value.layer_state_offset = geometry_.layer_state_offset;
    value.key_indices_offset = geometry_.key_indices_offset;
    value.key_norms_offset = geometry_.key_norms_offset;
    value.value_indices_offset = geometry_.value_indices_offset;
    value.value_norms_offset = geometry_.value_norms_offset;
    value.index_head_stride = geometry_.index_head_stride;
    value.index_layer_stride = geometry_.index_layer_stride;
    value.norm_head_stride = geometry_.norm_head_stride;
    value.norm_layer_stride = geometry_.norm_layer_stride;
    value.total_bytes = geometry_.total_bytes;
    std::memcpy(value.abi_id, abi_id.data(), abi_id.size());
    std::memcpy(mapping_, &value, sizeof(value));
    if (backing_ == KvBacking::kFile) {
      const size_t metadata_bytes = static_cast<size_t>(geometry_.key_indices_offset);
      if (sync_mapping(mapping_, metadata_bytes, MS_SYNC) != 0) {
        fail("failed to initialize full-model KV metadata: " +
             std::string(std::strerror(errno)));
      }
    }
  }

  void validate(uint32_t layers, uint32_t heads, uint32_t head_dim, uint32_t max_tokens,
                const std::array<uint8_t, 32>& abi_id) const {
    const CacheHeader& value = *header();
    if (!std::equal(kCacheMagic.begin(), kCacheMagic.end(), value.magic) ||
        value.version != kCacheVersion || value.header_bytes != kCacheHeaderBytes ||
        value.alignment != kCacheAlignment || value.flags != kCacheFlags ||
        value.batch_size != 1 || value.num_layers != layers || value.num_kv_heads != heads ||
        value.head_dim != head_dim || value.max_tokens != max_tokens ||
        value.packed_width != head_dim / 2 || value.projection_dtype != kQnnUfixedPoint16 ||
        value.norm_dtype != kQnnFloat16 || value.index_bits != 4 ||
        value.projection_layout != kProjectionLayoutBshd ||
        value.cache_layout != kCacheLayoutLhtc || value.total_bytes != bytes_ ||
        value.reserved0 != 0 ||
        std::any_of(std::begin(value.reserved), std::end(value.reserved),
                    [](uint8_t byte) { return byte != 0; }) ||
        std::memcmp(value.abi_id, abi_id.data(), abi_id.size()) != 0) {
      fail("KV cache metadata does not match full_model.plan");
    }
    if (value.layer_state_offset != geometry_.layer_state_offset ||
        value.key_indices_offset != geometry_.key_indices_offset ||
        value.key_norms_offset != geometry_.key_norms_offset ||
        value.value_indices_offset != geometry_.value_indices_offset ||
        value.value_norms_offset != geometry_.value_norms_offset ||
        value.index_head_stride != geometry_.index_head_stride ||
        value.index_layer_stride != geometry_.index_layer_stride ||
        value.norm_head_stride != geometry_.norm_head_stride ||
        value.norm_layer_stride != geometry_.norm_layer_stride) {
      fail("KV cache offset/stride table is invalid");
    }
    for (size_t layer = 0; layer < layers; ++layer) {
      const LayerState& layer_state = *state(layer);
      if (layer_state.committed_tokens > max_tokens ||
          layer_state.generation > value.generation || layer_state.reserved0 != 0 ||
          std::any_of(std::begin(layer_state.reserved), std::end(layer_state.reserved),
                      [](uint8_t byte) { return byte != 0; })) {
        fail("KV cache layer state is corrupt");
      }
    }
  }

  void release() noexcept {
    if (mapping_ != nullptr) {
      if (backing_ == KvBacking::kRpcmem) {
        if (g_kv_rpc_free != nullptr) g_kv_rpc_free(mapping_);
      } else {
        munmap(mapping_, bytes_);
      }
      mapping_ = nullptr;
    }
    if (fd_ >= 0) {
      if (locked_) flock(fd_, LOCK_UN);
      close(fd_);
      fd_ = -1;
    }
  }

  std::string path_;
  CacheGeometry geometry_;
  KvBacking backing_ = KvBacking::kFile;
  int fd_ = -1;
  uint8_t* mapping_ = nullptr;
  size_t bytes_ = 0;
  uint64_t inode_ = 0;
  bool locked_ = false;
};

class MappedFp16KvCache {
 public:
  MappedFp16KvCache(const std::string& path, uint32_t layers, uint32_t heads,
                    uint32_t head_dim, uint32_t max_tokens,
                    const std::array<uint8_t, 32>& abi_id,
                    KvBacking backing = KvBacking::kFile)
      : path_(path),
        geometry_(fp16_cache_geometry(layers, heads, head_dim, max_tokens)),
        backing_(backing) {
    const uint16_t endian_probe = 1;
    if (*reinterpret_cast<const uint8_t*>(&endian_probe) != 1) {
      fail("FP16 device KV ABI requires a little-endian CPU");
    }
    if (backing_ == KvBacking::kRpcmem) {
      if (!ensure_kv_rpcmem()) {
        fail("rpcmem KV backing requires libcdsprpc.so (rpcmem_alloc)");
      }
      if (geometry_.total_bytes >
          static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        fail("FP16 KV cache exceeds the rpcmem allocation limit");
      }
      bytes_ = static_cast<size_t>(geometry_.total_bytes);
      mapping_ = static_cast<uint8_t*>(g_kv_rpc_alloc(
          kKvRpcHeapSystem, kKvRpcFlags, static_cast<int>(bytes_)));
      if (mapping_ == nullptr) fail("rpcmem_alloc failed for the FP16 KV cache");
      try {
        if (reinterpret_cast<uintptr_t>(mapping_) % kCacheAlignment != 0) {
          fail("rpcmem FP16 KV base is not 64-byte aligned");
        }
        const int rpc_fd = g_kv_rpc_to_fd(mapping_);
        if (rpc_fd < 0) fail("rpcmem_to_fd failed for the FP16 KV cache");
        inode_ = static_cast<uint64_t>(rpc_fd);
        initialize(layers, heads, head_dim, max_tokens, abi_id);
        validate(layers, heads, head_dim, max_tokens, abi_id);
      } catch (...) {
        release();
        throw;
      }
      return;
    }
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ < 0) fail("cannot open FP16 cache " + path + ": " + std::strerror(errno));
    try {
      if (flock(fd_, LOCK_EX) != 0) {
        fail("cannot lock FP16 cache " + path + ": " + std::strerror(errno));
      }
      locked_ = true;
      struct stat status {};
      if (fstat(fd_, &status) != 0) {
        fail("cannot stat FP16 cache " + path + ": " + std::strerror(errno));
      }
      if (!S_ISREG(status.st_mode)) fail("FP16 KV cache path is not a regular file");
      const bool created = status.st_size == 0;
      if (created) {
        if (geometry_.total_bytes >
            static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
          fail("FP16 cache is too large for off_t");
        }
        if (ftruncate(fd_, static_cast<off_t>(geometry_.total_bytes)) != 0) {
          fail("cannot allocate FP16 cache " + path + ": " + std::strerror(errno));
        }
        status.st_size = static_cast<off_t>(geometry_.total_bytes);
      }
      if (status.st_size < 0 ||
          static_cast<uint64_t>(status.st_size) != geometry_.total_bytes) {
        fail("FP16 cache file size does not match the runtime schedule");
      }
      bytes_ = static_cast<size_t>(geometry_.total_bytes);
      mapping_ = static_cast<uint8_t*>(
          mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
      if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        fail("cannot mmap FP16 cache " + path + ": " + std::strerror(errno));
      }
      inode_ = static_cast<uint64_t>(status.st_ino);
      if (reinterpret_cast<uintptr_t>(mapping_) % kCacheAlignment != 0) {
        fail("FP16 cache mmap base is not 64-byte aligned");
      }
      if (created) initialize(layers, heads, head_dim, max_tokens, abi_id);
      validate(layers, heads, head_dim, max_tokens, abi_id);
    } catch (...) {
      release();
      throw;
    }
  }

  MappedFp16KvCache(const MappedFp16KvCache&) = delete;
  MappedFp16KvCache& operator=(const MappedFp16KvCache&) = delete;
  ~MappedFp16KvCache() { release(); }

  uint32_t sequence(size_t layer) const { return state(layer)->committed_tokens; }
  size_t head_dim() const { return header()->head_dim; }
  size_t capacity() const { return header()->max_tokens; }
  size_t bytes() const { return bytes_; }
  uint64_t inode() const { return inode_; }
  TqKvBufferDescriptor descriptor() {
    CacheHeader* const value = header();
    TqKvBufferDescriptor result{};
    result.struct_version = TQ_CUSTOM_OP_API_VERSION;
    result.encoding = TQ_KV_ENCODING_FLOAT16;
    result.semantics = TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED;
    result.alignment = value->alignment;
    result.allocation_identity = inode_;
    result.allocation_base = mapping_;
    result.allocation_bytes = bytes_;
    result.header_metadata = reinterpret_cast<uint8_t*>(value);
    result.sequence_metadata = mapping_ + value->layer_state_offset;
    result.packed_k_buffer = mapping_ + value->key_indices_offset;
    result.packed_v_buffer = mapping_ + value->value_indices_offset;
    result.sequence_metadata_offset = value->layer_state_offset;
    result.packed_k_offset = value->key_indices_offset;
    result.packed_v_offset = value->value_indices_offset;
    result.packed_head_stride = value->index_head_stride;
    result.packed_layer_stride = value->index_layer_stride;
    result.packed_token_bytes = value->packed_width;
    result.num_layers = value->num_layers;
    result.num_kv_heads = value->num_kv_heads;
    result.head_dim = value->head_dim;
    result.max_tokens = value->max_tokens;
    return result;
  }

  void flush() {
    if (backing_ == KvBacking::kRpcmem) return;   // durability is the snapshot
    if (sync_mapping(mapping_, bytes_, MS_SYNC) != 0) {
      fail("failed flushing FP16 KV cache: " + std::string(std::strerror(errno)));
    }
  }

  KvBacking backing() const { return backing_; }
  const uint8_t* data() const { return mapping_; }

 private:
  CacheHeader* header() { return reinterpret_cast<CacheHeader*>(mapping_); }
  const CacheHeader* header() const {
    return reinterpret_cast<const CacheHeader*>(mapping_);
  }

  LayerState* state(size_t layer) {
    if (layer >= header()->num_layers) fail("FP16 KV layer is out of range");
    return reinterpret_cast<LayerState*>(mapping_ + header()->layer_state_offset) + layer;
  }
  const LayerState* state(size_t layer) const {
    return const_cast<MappedFp16KvCache*>(this)->state(layer);
  }

  void initialize(uint32_t layers, uint32_t heads, uint32_t head_dim,
                  uint32_t max_tokens, const std::array<uint8_t, 32>& abi_id) {
    std::memset(mapping_, 0, bytes_);
    CacheHeader value{};
    std::memcpy(value.magic, kFp16CacheMagic.data(), kFp16CacheMagic.size());
    value.version = kFp16CacheVersion;
    value.header_bytes = kCacheHeaderBytes;
    value.alignment = kCacheAlignment;
    value.flags = kCacheFlags;
    value.batch_size = 1;
    value.num_layers = layers;
    value.num_kv_heads = heads;
    value.head_dim = head_dim;
    value.max_tokens = max_tokens;
    value.packed_width = head_dim * sizeof(uint16_t);
    value.projection_dtype = kQnnFloat16;
    value.norm_dtype = kQnnFloat16;
    value.index_bits = 16;
    value.projection_layout = kProjectionLayoutBshd;
    value.cache_layout = kCacheLayoutLhtd;
    value.layer_state_offset = geometry_.layer_state_offset;
    value.key_indices_offset = geometry_.key_indices_offset;
    value.value_indices_offset = geometry_.value_indices_offset;
    value.index_head_stride = geometry_.index_head_stride;
    value.index_layer_stride = geometry_.index_layer_stride;
    value.total_bytes = geometry_.total_bytes;
    std::memcpy(value.abi_id, abi_id.data(), abi_id.size());
    std::memcpy(mapping_, &value, sizeof(value));
    if (backing_ == KvBacking::kFile) {
      const size_t metadata_bytes = static_cast<size_t>(geometry_.key_indices_offset);
      if (sync_mapping(mapping_, metadata_bytes, MS_SYNC) != 0) {
        fail("failed initializing FP16 KV metadata: " +
             std::string(std::strerror(errno)));
      }
    }
  }

  void validate(uint32_t layers, uint32_t heads, uint32_t head_dim,
                uint32_t max_tokens, const std::array<uint8_t, 32>& abi_id) const {
    const CacheHeader& value = *header();
    if (!std::equal(kFp16CacheMagic.begin(), kFp16CacheMagic.end(), value.magic) ||
        value.version != kFp16CacheVersion || value.header_bytes != kCacheHeaderBytes ||
        value.alignment != kCacheAlignment || value.flags != kCacheFlags ||
        value.batch_size != 1 || value.num_layers != layers ||
        value.num_kv_heads != heads || value.head_dim != head_dim ||
        value.max_tokens != max_tokens ||
        value.packed_width != head_dim * sizeof(uint16_t) ||
        value.projection_dtype != kQnnFloat16 || value.norm_dtype != kQnnFloat16 ||
        value.index_bits != 16 || value.projection_layout != kProjectionLayoutBshd ||
        value.cache_layout != kCacheLayoutLhtd || value.reserved0 != 0 ||
        value.layer_state_offset != geometry_.layer_state_offset ||
        value.key_indices_offset != geometry_.key_indices_offset ||
        value.key_norms_offset != 0 ||
        value.value_indices_offset != geometry_.value_indices_offset ||
        value.value_norms_offset != 0 ||
        value.index_head_stride != geometry_.index_head_stride ||
        value.index_layer_stride != geometry_.index_layer_stride ||
        value.norm_head_stride != 0 || value.norm_layer_stride != 0 ||
        value.total_bytes != geometry_.total_bytes || value.total_bytes != bytes_ ||
        std::memcmp(value.abi_id, abi_id.data(), abi_id.size()) != 0 ||
        std::any_of(std::begin(value.reserved), std::end(value.reserved),
                    [](uint8_t byte) { return byte != 0; })) {
      fail("FP16 KV cache metadata does not match the runtime schedule");
    }
    for (size_t layer = 0; layer < layers; ++layer) {
      const LayerState& layer_state = *state(layer);
      if (layer_state.committed_tokens > max_tokens ||
          layer_state.generation > value.generation || layer_state.reserved0 != 0 ||
          std::any_of(std::begin(layer_state.reserved), std::end(layer_state.reserved),
                      [](uint8_t byte) { return byte != 0; })) {
        fail("FP16 KV cache layer state is corrupt");
      }
    }
  }

  void release() noexcept {
    if (mapping_ != nullptr) {
      if (backing_ == KvBacking::kRpcmem) {
        if (g_kv_rpc_free != nullptr) g_kv_rpc_free(mapping_);
      } else {
        munmap(mapping_, bytes_);
      }
      mapping_ = nullptr;
    }
    if (fd_ >= 0) {
      if (locked_) flock(fd_, LOCK_UN);
      close(fd_);
      fd_ = -1;
    }
  }

  std::string path_;
  CacheGeometry geometry_;
  KvBacking backing_ = KvBacking::kFile;
  int fd_ = -1;
  uint8_t* mapping_ = nullptr;
  size_t bytes_ = 0;
  uint64_t inode_ = 0;
  bool locked_ = false;
};

class KvCacheStore {
 public:
  virtual ~KvCacheStore() = default;
  virtual const char* mode() const = 0;
  virtual uint32_t sequence(size_t layer) const = 0;
  virtual size_t capacity() const = 0;
  virtual size_t bytes() const = 0;
  virtual uint64_t inode() const = 0;
  virtual size_t logical_vector_bytes() const = 0;
  virtual TqKvBufferDescriptor buffer_descriptor() = 0;
  virtual void flush() = 0;
  // Whether msync durability applies (file backing).  rpcmem backing persists
  // through the explicit post-run snapshot instead.
  virtual bool durable_sync() const = 0;
  virtual KvBacking backing() const = 0;
  // Post-run verification snapshot of the whole allocation (rpcmem backing).
  virtual void snapshot_to(const std::string& path) const = 0;
};

class TurboQuantKvStore final : public KvCacheStore {
 public:
  TurboQuantKvStore(const std::string& path, uint32_t layers, uint32_t heads,
                    uint32_t head_dim, uint32_t max_tokens,
                    const std::array<uint8_t, 32>& abi_id,
                    KvBacking backing = KvBacking::kFile)
      : cache_(path, layers, heads, head_dim, max_tokens, abi_id, backing) {}

  const char* mode() const override { return "tq4-lm-wht"; }
  uint32_t sequence(size_t layer) const override { return cache_.sequence(layer); }
  size_t capacity() const override { return cache_.capacity(); }
  size_t bytes() const override { return cache_.bytes(); }
  uint64_t inode() const override { return cache_.inode(); }
  size_t logical_vector_bytes() const override {
    return cache_.packed_width() + sizeof(uint16_t);
  }
  TqKvBufferDescriptor buffer_descriptor() override { return cache_.descriptor(); }
  void flush() override { cache_.flush(); }
  bool durable_sync() const override { return cache_.backing() == KvBacking::kFile; }
  KvBacking backing() const override { return cache_.backing(); }
  void snapshot_to(const std::string& path) const override {
    write_kv_snapshot(path, cache_.data(), cache_.bytes());
  }

 private:
  MappedKvCache cache_;
};

class Fp16KvStore final : public KvCacheStore {
 public:
  Fp16KvStore(const std::string& path, uint32_t layers, uint32_t heads,
              uint32_t head_dim, uint32_t max_tokens,
              const std::array<uint8_t, 32>& abi_id,
              KvBacking backing = KvBacking::kFile)
      : cache_(path, layers, heads, head_dim, max_tokens, abi_id, backing) {}

  const char* mode() const override { return "fp16"; }
  uint32_t sequence(size_t layer) const override { return cache_.sequence(layer); }
  size_t capacity() const override { return cache_.capacity(); }
  size_t bytes() const override { return cache_.bytes(); }
  uint64_t inode() const override { return cache_.inode(); }
  size_t logical_vector_bytes() const override {
    return checked_mul(cache_.head_dim(), sizeof(uint16_t), "FP16 logical vector bytes");
  }
  TqKvBufferDescriptor buffer_descriptor() override { return cache_.descriptor(); }
  void flush() override { cache_.flush(); }
  bool durable_sync() const override { return cache_.backing() == KvBacking::kFile; }
  KvBacking backing() const override { return cache_.backing(); }
  void snapshot_to(const std::string& path) const override {
    write_kv_snapshot(path, cache_.data(), cache_.bytes());
  }

 private:
  MappedFp16KvCache cache_;
};

#ifdef TQ_WITH_HTP_APPEND
// Production HTP KV-append adapter (device/tq_kv_append_htp.cpp).  Linked only
// into builds that define TQ_WITH_HTP_APPEND so the Phase-3B/3C probe builds,
// which compile this translation unit standalone, stay unchanged.
extern "C" uint32_t tq_kv_append_htp(const TqKvAppendInvocation* invocation);
extern "C" uint32_t tq_kv_append_htp_configure(const char*, const char*,
                                               const char*, const char*,
                                               const char*, const char*,
                                               const char*);
extern "C" uint32_t tq_kv_append_htp_prepare(uint64_t, uint32_t, uint32_t,
                                             uint32_t, char*, uint64_t);
extern "C" uint32_t tq_kv_append_htp_set_granularity(uint32_t);
extern "C" uint32_t tq_kv_append_htp_configure_layer_models(
    const char*, const char*, const char*, const char*);
extern "C" uint32_t tq_kv_append_htp_prepare_layer(
    uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, char*, uint64_t);
extern "C" uint32_t tq_kv_append_htp_borrow_runtime(
    uint64_t, const void**, void**, void**, char*, uint64_t);
extern "C" uint32_t tq_kv_append_htp_release_runtime(
    void*, char*, uint64_t);
extern "C" void tq_kv_append_htp_counters(uint64_t*, uint64_t*, uint64_t*,
                                          uint64_t*, uint64_t*, uint64_t*,
                                          uint64_t*, uint64_t*);
extern "C" void tq_kv_append_htp_timings(uint64_t*, uint64_t*, uint64_t*);
extern "C" void tq_kv_append_htp_reset_counters(void);
extern "C" void tq_kv_append_htp_sessions(uint64_t*);
extern "C" void tq_kv_append_htp_shutdown(void);

// RAII: the adapter's QNN session is torn down on every exit path, including
// failures thrown out of the run loop.
struct HtpAppendAdapterGuard {
  bool active = false;
  ~HtpAppendAdapterGuard() {
    if (active) tq_kv_append_htp_shutdown();
  }
};

// Covers the narrow interval after borrow_runtime() increments the owner's
// lease count and before configure_shared() adopts that lease.  Any exception
// or configuration failure releases it; after successful adoption attention's
// shutdown owns the release obligation.
struct HtpAppendRuntimeLeaseGuard {
  void* backend_handle = nullptr;
  bool active = false;
  ~HtpAppendRuntimeLeaseGuard() {
    if (!active) return;
    std::array<char, 512> release_error{};
    (void)tq_kv_append_htp_release_runtime(
        backend_handle, release_error.data(), release_error.size());
  }
};
#endif  // TQ_WITH_HTP_APPEND

#ifdef TQ_WITH_HTP_ATTENTION
struct HtpAttentionAdapterGuard {
  bool active = false;
  ~HtpAttentionAdapterGuard() {
    if (active) tq_decode_attention_htp_shutdown();
  }
};
#endif  // TQ_WITH_HTP_ATTENTION

#ifdef TQ_WITH_HTP_DECODER
struct HtpDecoderResidentGuard {
  bool active = false;
  ~HtpDecoderResidentGuard() {
    if (active) tq_decoder_resident_htp_shutdown();
  }
};
struct HtpDecoderLayerGuard {
  ~HtpDecoderLayerGuard() { tq_decoder_layer_htp_shutdown(); }
};
#endif  // TQ_WITH_HTP_DECODER

void head_norm_rope(std::vector<float>* states, size_t rows, size_t heads,
                    size_t head_dim, const std::vector<float>& norm_weight,
                    size_t position_start, float epsilon, float theta) {
  if (states->size() != checked_product({rows, heads, head_dim}, "head tensor") ||
      norm_weight.size() != head_dim || head_dim < 2 || (head_dim & 1) != 0 ||
      theta <= 0.0f) {
    fail("Q/K head norm or RoPE shape/configuration mismatch");
  }
  const size_t half = head_dim / 2;
  std::vector<float> inverse_frequency(half);
  for (size_t channel = 0; channel < half; ++channel) {
    inverse_frequency[channel] =
        std::pow(theta, -2.0f * static_cast<float>(channel) / static_cast<float>(head_dim));
  }
  std::vector<float> normalized(head_dim);
  for (size_t row = 0; row < rows; ++row) {
    const float position = static_cast<float>(position_start + row);
    for (size_t head = 0; head < heads; ++head) {
      const size_t base = (row * heads + head) * head_dim;
      float sum = 0.0f;
      for (size_t channel = 0; channel < head_dim; ++channel) {
        const float value = (*states)[base + channel];
        sum += value * value;
      }
      const float inverse = 1.0f / std::sqrt(sum / static_cast<float>(head_dim) + epsilon);
      for (size_t channel = 0; channel < head_dim; ++channel) {
        normalized[channel] = (*states)[base + channel] * inverse * norm_weight[channel];
      }
      for (size_t channel = 0; channel < half; ++channel) {
        const float angle = position * inverse_frequency[channel];
        const float cosine = std::cos(angle);
        const float sine = std::sin(angle);
        const float first = normalized[channel];
        const float second = normalized[channel + half];
        (*states)[base + channel] = first * cosine - second * sine;
        (*states)[base + channel + half] = second * cosine + first * sine;
      }
    }
  }
}

struct LayerConstants {
  std::vector<float> input_norm;
  std::vector<float> post_norm;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  Rotation key_rotation;
  Rotation value_rotation;
  std::vector<float> codebook;
};

TqTransformDescriptor tq_transform_descriptor(
    const Rotation& rotation, const std::vector<float>& codebook) {
  if (rotation.signs_in.size() > std::numeric_limits<uint32_t>::max() ||
      rotation.signs_out.size() != rotation.signs_in.size() ||
      codebook.size() > std::numeric_limits<uint32_t>::max()) {
    fail("TurboQuant transform metadata exceeds the custom-op ABI");
  }
  TqTransformDescriptor result{};
  result.signs_in = rotation.signs_in.data();
  result.signs_out = rotation.signs_out.data();
  result.signs_count = static_cast<uint32_t>(rotation.signs_in.size());
  result.codebook = codebook.data();
  result.codebook_count = static_cast<uint32_t>(codebook.size());
  return result;
}

struct CacheReadTotals {
  uint64_t key_vectors = 0;
  uint64_t value_vectors = 0;
  uint64_t key_bytes = 0;
  uint64_t value_bytes = 0;
};

struct AttentionPerformance {
  uint64_t calls = 0;
  uint64_t qk_norm_rope_ns = 0;
  uint64_t score_key_ns = 0;
  uint64_t value_ns = 0;
  uint64_t append_ns = 0;
  uint64_t commit_ns = 0;
  uint64_t total_ns = 0;
  uint64_t logical_read_bytes = 0;
  uint64_t logical_append_bytes = 0;
};

struct AttentionResult {
  std::vector<float> output;
  AttentionPerformance performance;
};

struct AttentionShadowMetrics {
  double relative_rms = 0.0;
  double cosine = 1.0;
  double normalized_max_abs = 0.0;
  double max_abs = 0.0;
};

AttentionShadowMetrics compare_attention_contexts(
    const std::vector<float>& reference, const std::vector<float>& candidate) {
  if (reference.size() != candidate.size() || reference.empty()) {
    fail("attention shadow tensors have incompatible shapes");
  }
  long double reference_energy = 0.0L;
  long double candidate_energy = 0.0L;
  long double difference_energy = 0.0L;
  long double dot = 0.0L;
  double reference_absmax = 0.0;
  double difference_absmax = 0.0;
  for (size_t index = 0; index < reference.size(); ++index) {
    const double ref = static_cast<double>(reference[index]);
    const double value = static_cast<double>(candidate[index]);
    if (!std::isfinite(ref) || !std::isfinite(value)) {
      fail("attention shadow comparison contains a non-finite value");
    }
    const double difference = value - ref;
    reference_energy += static_cast<long double>(ref) * ref;
    candidate_energy += static_cast<long double>(value) * value;
    difference_energy += static_cast<long double>(difference) * difference;
    dot += static_cast<long double>(ref) * value;
    reference_absmax = std::max(reference_absmax, std::abs(ref));
    difference_absmax = std::max(difference_absmax, std::abs(difference));
  }
  const long double energy_floor = 1.0e-30L;
  const long double ref_energy = std::max(reference_energy, energy_floor);
  const long double cand_energy = std::max(candidate_energy, energy_floor);
  AttentionShadowMetrics result;
  result.relative_rms =
      static_cast<double>(std::sqrt(difference_energy / ref_energy));
  result.cosine =
      static_cast<double>(dot / std::sqrt(ref_energy * cand_energy));
  result.max_abs = difference_absmax;
  result.normalized_max_abs =
      difference_absmax / std::max(reference_absmax, 1.0e-30);
  return result;
}

void add_attention_performance(AttentionPerformance* total,
                               const AttentionPerformance& value) {
  total->calls = checked_add_u64(total->calls, value.calls, "attention calls");
  total->qk_norm_rope_ns = checked_add_u64(
      total->qk_norm_rope_ns, value.qk_norm_rope_ns, "attention QK/RoPE time");
  total->score_key_ns = checked_add_u64(
      total->score_key_ns, value.score_key_ns, "attention score/key time");
  total->value_ns = checked_add_u64(
      total->value_ns, value.value_ns, "attention value time");
  total->append_ns = checked_add_u64(
      total->append_ns, value.append_ns, "attention append time");
  total->commit_ns = checked_add_u64(
      total->commit_ns, value.commit_ns, "attention commit time");
  total->total_ns = checked_add_u64(
      total->total_ns, value.total_ns, "attention total time");
  total->logical_read_bytes = checked_add_u64(
      total->logical_read_bytes, value.logical_read_bytes,
      "attention logical read bytes");
  total->logical_append_bytes = checked_add_u64(
      total->logical_append_bytes, value.logical_append_bytes,
      "attention logical append bytes");
}

void fold_checksum(uint64_t* aggregate, uint64_t value) {
  *aggregate ^= value + UINT64_C(0x9e3779b97f4a7c15) + (*aggregate << 6) +
                (*aggregate >> 2);
}

const char* tq_kv_mode(const TqKvBufferDescriptor& buffer) {
  switch (buffer.encoding) {
    case TQ_KV_ENCODING_TURBOQUANT4:
      return "tq4-lm-wht";
    case TQ_KV_ENCODING_FLOAT16:
      return "fp16";
  }
  fail("application KV descriptor has an unsupported encoding");
}

CacheHeader* tq_kv_header(const TqKvBufferDescriptor& buffer) {
  return reinterpret_cast<CacheHeader*>(buffer.header_metadata);
}

LayerState* tq_kv_layer_metadata(const TqKvBufferDescriptor& buffer) {
  return reinterpret_cast<LayerState*>(buffer.sequence_metadata);
}

uint8_t* tq_descriptor_address(const TqKvBufferDescriptor& buffer, uint64_t offset,
                               const std::string& what) {
  if (offset >= buffer.allocation_bytes ||
      offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    fail(what + " offset exceeds the application KV allocation");
  }
  return buffer.allocation_base + static_cast<size_t>(offset);
}

uint64_t tq_plane_end(uint64_t offset, uint32_t layers, uint32_t heads,
                      uint32_t tokens, uint64_t layer_stride, uint64_t head_stride,
                      uint32_t token_bytes, const std::string& what) {
  if (layers == 0 || heads == 0 || tokens == 0 || token_bytes == 0) {
    fail(what + " has an empty dimension");
  }
  uint64_t result = offset;
  result = checked_add_u64(
      result, checked_mul_u64(layers - 1, layer_stride, what), what);
  result = checked_add_u64(
      result, checked_mul_u64(heads - 1, head_stride, what), what);
  result = checked_add_u64(
      result, checked_mul_u64(tokens, token_bytes, what), what);
  return result;
}

void validate_tq_kv_buffer_descriptor(const TqKvBufferDescriptor& buffer) {
  if (buffer.struct_version != TQ_CUSTOM_OP_API_VERSION ||
      buffer.semantics != TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED ||
      buffer.allocation_identity == 0 || buffer.allocation_base == nullptr ||
      buffer.header_metadata == nullptr || buffer.sequence_metadata == nullptr ||
      buffer.packed_k_buffer == nullptr ||
      buffer.packed_v_buffer == nullptr || buffer.allocation_bytes < kCacheHeaderBytes ||
      buffer.allocation_bytes >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
      buffer.alignment != kCacheAlignment ||
      reinterpret_cast<uintptr_t>(buffer.allocation_base) % buffer.alignment != 0) {
    fail("application KV buffer descriptor is incomplete or misaligned");
  }
  if (buffer.header_metadata != buffer.allocation_base) {
    fail("application KV header is not part of the shared allocation");
  }
  const CacheHeader& header = *tq_kv_header(buffer);
  if (header.header_bytes != kCacheHeaderBytes ||
      header.alignment != buffer.alignment || header.flags != kCacheFlags ||
      header.batch_size != 1 || header.reserved0 != 0 ||
      std::any_of(std::begin(header.reserved), std::end(header.reserved),
                  [](uint8_t byte) { return byte != 0; }) ||
      header.total_bytes != buffer.allocation_bytes ||
      header.num_layers != buffer.num_layers ||
      header.num_kv_heads != buffer.num_kv_heads ||
      header.head_dim != buffer.head_dim || header.max_tokens != buffer.max_tokens ||
      header.index_head_stride != buffer.packed_head_stride ||
      header.index_layer_stride != buffer.packed_layer_stride ||
      header.key_indices_offset != buffer.packed_k_offset ||
      header.value_indices_offset != buffer.packed_v_offset ||
      buffer.num_layers == 0 || buffer.num_kv_heads == 0 ||
      buffer.head_dim == 0 || buffer.max_tokens == 0) {
    fail("application KV descriptor disagrees with its allocation header");
  }
  if (buffer.sequence_metadata !=
          tq_descriptor_address(buffer, header.layer_state_offset,
                                "KV layer metadata") ||
      buffer.sequence_metadata_offset != header.layer_state_offset ||
      buffer.packed_k_buffer != tq_descriptor_address(
                                    buffer, buffer.packed_k_offset, "packed K") ||
      buffer.packed_v_buffer != tq_descriptor_address(
                                    buffer, buffer.packed_v_offset, "packed V")) {
    fail("application KV descriptor contains a pointer outside its declared planes");
  }
  const uint64_t packed_k_end = tq_plane_end(
      buffer.packed_k_offset, buffer.num_layers, buffer.num_kv_heads,
      buffer.max_tokens, buffer.packed_layer_stride, buffer.packed_head_stride,
      buffer.packed_token_bytes, "packed K plane");
  const uint64_t packed_v_end = tq_plane_end(
      buffer.packed_v_offset, buffer.num_layers, buffer.num_kv_heads,
      buffer.max_tokens, buffer.packed_layer_stride, buffer.packed_head_stride,
      buffer.packed_token_bytes, "packed V plane");
  if (packed_k_end > buffer.allocation_bytes || packed_v_end > buffer.allocation_bytes) {
    fail("application KV packed plane exceeds its allocation");
  }

  if (buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4) {
    const CacheGeometry expected =
        cache_geometry(buffer.num_layers, buffer.num_kv_heads, buffer.head_dim,
                       buffer.max_tokens);
    if (!std::equal(kCacheMagic.begin(), kCacheMagic.end(), header.magic) ||
        header.version != kCacheVersion || header.index_bits != 4 ||
        header.projection_dtype != kQnnUfixedPoint16 ||
        header.norm_dtype != kQnnFloat16 ||
        header.projection_layout != kProjectionLayoutBshd ||
        header.cache_layout != kCacheLayoutLhtc ||
        buffer.packed_token_bytes != buffer.head_dim / 2 ||
        buffer.metadata_token_bytes != sizeof(uint16_t) ||
        buffer.k_metadata == nullptr || buffer.v_metadata == nullptr ||
        header.key_norms_offset != buffer.k_metadata_offset ||
        header.value_norms_offset != buffer.v_metadata_offset ||
        header.norm_head_stride != buffer.metadata_head_stride ||
        header.norm_layer_stride != buffer.metadata_layer_stride ||
        header.layer_state_offset != expected.layer_state_offset ||
        header.key_indices_offset != expected.key_indices_offset ||
        header.key_norms_offset != expected.key_norms_offset ||
        header.value_indices_offset != expected.value_indices_offset ||
        header.value_norms_offset != expected.value_norms_offset ||
        header.index_head_stride != expected.index_head_stride ||
        header.index_layer_stride != expected.index_layer_stride ||
        header.norm_head_stride != expected.norm_head_stride ||
        header.norm_layer_stride != expected.norm_layer_stride ||
        header.total_bytes != expected.total_bytes ||
        buffer.k_metadata != tq_descriptor_address(
                                 buffer, buffer.k_metadata_offset, "K metadata") ||
        buffer.v_metadata != tq_descriptor_address(
                                 buffer, buffer.v_metadata_offset, "V metadata")) {
      fail("TurboQuant application KV descriptor is incompatible with tqkv-device-v2");
    }
    const uint64_t k_metadata_end = tq_plane_end(
        buffer.k_metadata_offset, buffer.num_layers, buffer.num_kv_heads,
        buffer.max_tokens, buffer.metadata_layer_stride,
        buffer.metadata_head_stride, buffer.metadata_token_bytes,
        "K metadata plane");
    const uint64_t v_metadata_end = tq_plane_end(
        buffer.v_metadata_offset, buffer.num_layers, buffer.num_kv_heads,
        buffer.max_tokens, buffer.metadata_layer_stride,
        buffer.metadata_head_stride, buffer.metadata_token_bytes,
        "V metadata plane");
    if (k_metadata_end > buffer.allocation_bytes ||
        v_metadata_end > buffer.allocation_bytes) {
      fail("TurboQuant metadata plane exceeds its application allocation");
    }
  } else if (buffer.encoding == TQ_KV_ENCODING_FLOAT16) {
    const CacheGeometry expected = fp16_cache_geometry(
        buffer.num_layers, buffer.num_kv_heads, buffer.head_dim,
        buffer.max_tokens);
    if (!std::equal(kFp16CacheMagic.begin(), kFp16CacheMagic.end(), header.magic) ||
        header.version != kFp16CacheVersion || header.index_bits != 16 ||
        header.projection_dtype != kQnnFloat16 ||
        header.norm_dtype != kQnnFloat16 ||
        header.projection_layout != kProjectionLayoutBshd ||
        header.cache_layout != kCacheLayoutLhtd ||
        buffer.packed_token_bytes !=
            checked_mul(buffer.head_dim, sizeof(uint16_t),
                        "FP16 application KV token bytes") ||
        buffer.metadata_token_bytes != 0 || buffer.k_metadata != nullptr ||
        buffer.v_metadata != nullptr || buffer.k_metadata_offset != 0 ||
        buffer.v_metadata_offset != 0 || buffer.metadata_head_stride != 0 ||
        buffer.metadata_layer_stride != 0 ||
        header.layer_state_offset != expected.layer_state_offset ||
        header.key_indices_offset != expected.key_indices_offset ||
        header.value_indices_offset != expected.value_indices_offset ||
        header.index_head_stride != expected.index_head_stride ||
        header.index_layer_stride != expected.index_layer_stride ||
        header.total_bytes != expected.total_bytes) {
      fail("FP16 application KV descriptor is incompatible with its baseline ABI");
    }
  } else {
    fail("application KV descriptor has an unsupported encoding");
  }

  const LayerState* const layer_metadata = tq_kv_layer_metadata(buffer);
  for (size_t layer = 0; layer < buffer.num_layers; ++layer) {
    const LayerState& state = layer_metadata[layer];
    if (state.committed_tokens > buffer.max_tokens ||
        state.generation > header.generation || state.reserved0 != 0 ||
        std::any_of(std::begin(state.reserved), std::end(state.reserved),
                    [](uint8_t byte) { return byte != 0; })) {
      fail("application KV layer metadata is corrupt");
    }
  }
}

uint8_t* tq_packed_vector_address(const TqKvBufferDescriptor& buffer, bool key,
                                  size_t layer, size_t head, size_t token) {
  if (layer >= buffer.num_layers || head >= buffer.num_kv_heads ||
      token >= buffer.max_tokens) {
    fail("application KV vector address is out of range");
  }
  uint64_t offset = key ? buffer.packed_k_offset : buffer.packed_v_offset;
  offset = checked_add_u64(
      offset, checked_mul_u64(layer, buffer.packed_layer_stride,
                              "application KV layer offset"),
      "application KV vector offset");
  offset = checked_add_u64(
      offset, checked_mul_u64(head, buffer.packed_head_stride,
                              "application KV head offset"),
      "application KV vector offset");
  offset = checked_add_u64(
      offset, checked_mul_u64(token, buffer.packed_token_bytes,
                              "application KV token offset"),
      "application KV vector offset");
  return tq_descriptor_address(buffer, offset, "application KV vector");
}

uint8_t* tq_metadata_address(const TqKvBufferDescriptor& buffer, bool key,
                             size_t layer, size_t head, size_t token) {
  if (buffer.encoding != TQ_KV_ENCODING_TURBOQUANT4 ||
      layer >= buffer.num_layers || head >= buffer.num_kv_heads ||
      token >= buffer.max_tokens) {
    fail("TurboQuant metadata address is out of range");
  }
  uint64_t offset = key ? buffer.k_metadata_offset : buffer.v_metadata_offset;
  offset = checked_add_u64(
      offset, checked_mul_u64(layer, buffer.metadata_layer_stride,
                              "TurboQuant metadata layer offset"),
      "TurboQuant metadata offset");
  offset = checked_add_u64(
      offset, checked_mul_u64(head, buffer.metadata_head_stride,
                              "TurboQuant metadata head offset"),
      "TurboQuant metadata offset");
  offset = checked_add_u64(
      offset, checked_mul_u64(token, buffer.metadata_token_bytes,
                              "TurboQuant metadata token offset"),
      "TurboQuant metadata offset");
  return tq_descriptor_address(buffer, offset, "TurboQuant metadata");
}

void validate_tq_transform(const TqTransformDescriptor& transform,
                           size_t dimension) {
  if (transform.signs_in == nullptr || transform.signs_out == nullptr ||
      transform.codebook == nullptr || transform.signs_count != dimension ||
      transform.codebook_count != 16) {
    fail("TurboQuant transform metadata is incomplete");
  }
  for (size_t channel = 0; channel < dimension; ++channel) {
    if (!std::isfinite(transform.signs_in[channel]) ||
        !std::isfinite(transform.signs_out[channel])) {
      fail("TurboQuant transform signs are non-finite");
    }
  }
  for (size_t index = 0; index < transform.codebook_count; ++index) {
    if (!std::isfinite(transform.codebook[index]) ||
        (index != 0 &&
         transform.codebook[index] < transform.codebook[index - 1])) {
      fail("TurboQuant codebook is invalid");
    }
  }
}

std::vector<float> tq_rotate_forward(
    const float* values, size_t dimension,
    const TqTransformDescriptor& transform, float* norm_out) {
  float norm_squared = 0.0f;
  for (size_t index = 0; index < dimension; ++index) {
    if (!std::isfinite(values[index])) {
      fail("TurboQuant KV append received a non-finite value");
    }
    norm_squared += values[index] * values[index];
  }
  const float norm = std::sqrt(norm_squared);
  if (!std::isfinite(norm)) fail("TurboQuant KV norm is non-finite");
  *norm_out = norm;
  std::vector<float> result(dimension, 0.0f);
  if (norm <= 1.0e-12f) return result;
  for (size_t index = 0; index < dimension; ++index) {
    result[index] = values[index] / norm * transform.signs_in[index];
  }
  fwht(&result);
  for (size_t index = 0; index < dimension; ++index) {
    result[index] *= transform.signs_out[index];
  }
  return result;
}

void tq_store_vector_cpu(const float* values, size_t dimension,
                         const TqTransformDescriptor& transform,
                         const TqKvBufferDescriptor& buffer, bool key,
                         size_t layer, size_t head, size_t token) {
  if (values == nullptr || dimension != buffer.head_dim) {
    fail("application KV append dimension mismatch");
  }
  uint8_t* const destination =
      tq_packed_vector_address(buffer, key, layer, head, token);
  if (buffer.encoding == TQ_KV_ENCODING_FLOAT16) {
    auto* const fp16 = reinterpret_cast<uint16_t*>(destination);
    for (size_t channel = 0; channel < dimension; ++channel) {
      if (!std::isfinite(values[channel])) {
        fail("FP16 KV append received a non-finite value");
      }
      const float bounded =
          std::max(-65504.0f, std::min(65504.0f, values[channel]));
      fp16[channel] = float_to_half(bounded);
    }
    return;
  }

  float norm = 0.0f;
  const std::vector<float> rotated =
      tq_rotate_forward(values, dimension, transform, &norm);
  const uint16_t encoded_norm = float_to_half(std::min(norm, 65504.0f));
  std::memcpy(tq_metadata_address(buffer, key, layer, head, token),
              &encoded_norm, sizeof(encoded_norm));
  std::memset(destination, 0, buffer.packed_token_bytes);
  std::array<float, 15> boundaries{};
  for (size_t index = 0; index < boundaries.size(); ++index) {
    boundaries[index] =
        (transform.codebook[index] + transform.codebook[index + 1]) * 0.5f;
  }
  for (size_t channel = 0; channel < dimension; ++channel) {
    const auto found =
        std::lower_bound(boundaries.begin(), boundaries.end(), rotated[channel]);
    const uint8_t code =
        static_cast<uint8_t>(found - boundaries.begin());
    if ((channel & 1) == 0) {
      destination[channel / 2] = code;
    } else {
      destination[channel / 2] |= static_cast<uint8_t>(code << 4);
    }
  }
}

std::vector<float> tq_load_vector_cpu(
    const TqKvBufferDescriptor& buffer, bool key, size_t layer, size_t token,
    size_t head, uint32_t sequence_length,
    const TqTransformDescriptor& transform) {
  if (sequence_length > buffer.max_tokens || token >= sequence_length) {
    fail("application KV read exceeds the explicit sequence length");
  }
  const uint8_t* const source =
      tq_packed_vector_address(buffer, key, layer, head, token);
  std::vector<float> result(buffer.head_dim);
  if (buffer.encoding == TQ_KV_ENCODING_FLOAT16) {
    const auto* const fp16 = reinterpret_cast<const uint16_t*>(source);
    for (size_t channel = 0; channel < result.size(); ++channel) {
      result[channel] = half_to_float(fp16[channel]);
      if (!std::isfinite(result[channel])) {
        fail("FP16 KV cache contains a non-finite value");
      }
    }
    return result;
  }

  for (size_t channel = 0; channel < result.size(); ++channel) {
    const uint8_t byte = source[channel / 2];
    const uint8_t index =
        (channel & 1) == 0 ? byte & 0x0f : byte >> 4;
    result[channel] =
        transform.codebook[index] * transform.signs_out[channel];
  }
  fwht(&result);
  uint16_t encoded_norm = 0;
  std::memcpy(&encoded_norm,
              tq_metadata_address(buffer, key, layer, head, token),
              sizeof(encoded_norm));
  const float norm = half_to_float(encoded_norm);
  if (!std::isfinite(norm)) {
    fail("TurboQuant KV metadata contains a non-finite norm");
  }
  for (size_t channel = 0; channel < result.size(); ++channel) {
    result[channel] *= transform.signs_in[channel] * norm;
  }
  return result;
}

void tq_commit_application_buffer(const TqKvBufferDescriptor& buffer,
                                  size_t layer, uint32_t committed_tokens,
                                  bool durable_sync = true) {
  validate_tq_kv_buffer_descriptor(buffer);
  if (layer >= buffer.num_layers || committed_tokens > buffer.max_tokens) {
    fail("application KV commit exceeds its buffer geometry");
  }
  LayerState* const state = &tq_kv_layer_metadata(buffer)[layer];
  if (committed_tokens < state->committed_tokens) {
    fail("application KV commit cannot move backwards");
  }

  if (durable_sync && buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4) {
    if (sync_mapping(buffer.allocation_base,
                     static_cast<size_t>(buffer.allocation_bytes), MS_SYNC) != 0) {
      fail("failed to persist full-model KV payload: " +
           std::string(std::strerror(errno)));
    }
  }

  CacheHeader* const header = tq_kv_header(buffer);
  const uint64_t old_header_generation = header->generation;
  const uint64_t old_layer_generation = state->generation;
  const uint32_t old_committed_tokens = state->committed_tokens;
  const uint64_t next =
      checked_add_u64(old_header_generation, 1, "KV generation");
  header->generation = next;
  state->generation = next;
  state->committed_tokens = committed_tokens;

  if (durable_sync && buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4) {
    const size_t metadata_bytes =
        static_cast<size_t>(buffer.packed_k_offset);
    if (sync_mapping(buffer.allocation_base, metadata_bytes, MS_SYNC) != 0) {
      const int commit_error = errno;
      header->generation = old_header_generation;
      state->generation = old_layer_generation;
      state->committed_tokens = old_committed_tokens;
      const int rollback_result =
          sync_mapping(buffer.allocation_base, metadata_bytes, MS_SYNC);
      const int rollback_error = errno;
      std::string message = "failed to commit full-model KV metadata: " +
                            std::string(std::strerror(commit_error));
      if (rollback_result != 0) {
        message += "; metadata rollback also failed: ";
        message += std::strerror(rollback_error);
      }
      fail(message);
    }
  }
}

// Single source of truth for KV-append invocation validation. Both the CPU
// kernel below and the HTP adapter (device/tq_kv_append_htp.cpp, through the
// tq_kv_append_validate entry point) run exactly these checks, so the two
// backends cannot drift apart. Messages are unchanged from the original CPU
// implementation so existing log consumers keep matching.
void tq_validate_kv_append_invocation(const TqKvAppendInvocation& invocation) {
  if (invocation.kv_buffer == nullptr || invocation.metrics == nullptr ||
      invocation.k_new.data == nullptr || invocation.v_new.data == nullptr ||
      invocation.rows == 0 || invocation.collect_performance > 1) {
    fail("TQ_KV_APPEND_CPU invocation is incomplete");
  }
  const TqKvBufferDescriptor& buffer = *invocation.kv_buffer;
  validate_tq_kv_buffer_descriptor(buffer);
  const size_t elements = checked_product(
      {invocation.rows, invocation.kv_heads, invocation.head_dim},
      "KV append tensor");
  if (invocation.k_new.element_count != elements ||
      invocation.v_new.element_count != elements ||
      invocation.kv_heads != buffer.num_kv_heads ||
      invocation.head_dim != buffer.head_dim ||
      invocation.layer >= buffer.num_layers) {
    fail("TQ_KV_APPEND_CPU tensor or buffer geometry mismatch");
  }
  const uint32_t committed =
      tq_kv_layer_metadata(buffer)[invocation.layer].committed_tokens;
  if (committed != invocation.position) {
    fail("TQ_KV_APPEND_CPU position differs from committed sequence length");
  }
  if (invocation.rows >
      std::numeric_limits<uint32_t>::max() - invocation.position ||
      invocation.position + invocation.rows > buffer.max_tokens) {
    fail("TQ_KV_APPEND_CPU exceeds KV capacity");
  }
  if (buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4) {
    validate_tq_transform(invocation.k_transform, invocation.head_dim);
    validate_tq_transform(invocation.v_transform, invocation.head_dim);
  }
}

void tq_kv_append_cpu_impl(const TqKvAppendInvocation& invocation) {
  tq_validate_kv_append_invocation(invocation);
  const TqKvBufferDescriptor& buffer = *invocation.kv_buffer;

  *invocation.metrics = TqKvAppendMetrics{};
  PerformanceTimePoint append_started{};
  if (invocation.collect_performance != 0) {
    append_started = PerformanceClock::now();
  }
  for (size_t row = 0; row < invocation.rows; ++row) {
    for (size_t head = 0; head < invocation.kv_heads; ++head) {
      const size_t token = static_cast<size_t>(invocation.position) + row;
      tq_store_vector_cpu(
          &invocation.k_new.data[
              (row * invocation.kv_heads + head) * invocation.head_dim],
          invocation.head_dim, invocation.k_transform, buffer, true,
          invocation.layer, head, token);
      tq_store_vector_cpu(
          &invocation.v_new.data[
              (row * invocation.kv_heads + head) * invocation.head_dim],
          invocation.head_dim, invocation.v_transform, buffer, false,
          invocation.layer, head, token);
    }
  }
  if (invocation.collect_performance != 0) {
    invocation.metrics->append_ns =
        elapsed_ns(append_started, PerformanceClock::now(),
                   "TQ_KV_APPEND_CPU payload");
  }
  const uint64_t appended_vectors = checked_mul_u64(
      checked_mul_u64(invocation.rows, invocation.kv_heads,
                      "KV append vectors"),
      UINT64_C(2), "KV append K/V vectors");
  const uint64_t vector_bytes =
      buffer.packed_token_bytes + buffer.metadata_token_bytes;
  invocation.metrics->logical_append_bytes =
      checked_mul_u64(appended_vectors, vector_bytes,
                      "KV append logical bytes");
}

size_t tq_validate_decode_attention_invocation(
    const TqDecodeAttentionInvocation& invocation) {
  if (invocation.kv_buffer == nullptr || invocation.metrics == nullptr ||
      invocation.query.data == nullptr || invocation.context.data == nullptr ||
      invocation.attention_mask.query_rows == 0 ||
      invocation.collect_performance > 1) {
    fail("TQ_DECODE_ATTENTION_CPU invocation is incomplete");
  }
  const TqKvBufferDescriptor& buffer = *invocation.kv_buffer;
  validate_tq_kv_buffer_descriptor(buffer);
  const size_t rows = invocation.attention_mask.query_rows;
  const size_t query_elements = checked_product(
      {rows, invocation.query_heads, invocation.head_dim}, "query tensor");
  if (invocation.query.element_count != query_elements ||
      invocation.context.element_count != query_elements ||
      invocation.query_heads == 0 || invocation.kv_heads == 0 ||
      invocation.query_heads % invocation.kv_heads != 0 ||
      invocation.kv_heads != buffer.num_kv_heads ||
      invocation.head_dim != buffer.head_dim ||
      invocation.layer >= buffer.num_layers) {
    fail("TQ_DECODE_ATTENTION_CPU tensor or buffer geometry mismatch");
  }
  const TqAttentionMaskDescriptor& mask = invocation.attention_mask;
  const uint32_t committed =
      tq_kv_layer_metadata(buffer)[invocation.layer].committed_tokens;
  if (mask.kind != TQ_ATTENTION_MASK_CAUSAL ||
      mask.query_position != committed ||
      mask.sequence_length < mask.query_position ||
      mask.query_rows > mask.sequence_length - mask.query_position ||
      mask.sequence_length != mask.query_position + mask.query_rows ||
      mask.sequence_length > buffer.max_tokens) {
    fail("TQ_DECODE_ATTENTION_CPU causal mask/sequence contract mismatch");
  }
  if (buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4) {
    validate_tq_transform(invocation.k_transform, invocation.head_dim);
    validate_tq_transform(invocation.v_transform, invocation.head_dim);
  }
  return query_elements;
}

void tq_decode_attention_cpu_impl(
    const TqDecodeAttentionInvocation& invocation) {
  const size_t query_elements =
      tq_validate_decode_attention_invocation(invocation);
  const TqKvBufferDescriptor& buffer = *invocation.kv_buffer;
  const size_t rows = invocation.attention_mask.query_rows;
  const TqAttentionMaskDescriptor& mask = invocation.attention_mask;

  *invocation.metrics = TqDecodeAttentionMetrics{};
  invocation.metrics->prior_key_checksum = UINT64_C(1469598103934665603);
  invocation.metrics->prior_value_checksum = UINT64_C(1469598103934665603);
  std::fill(invocation.context.data,
            invocation.context.data + query_elements, 0.0f);
  const size_t groups = invocation.query_heads / invocation.kv_heads;
  const float scale =
      1.0f / std::sqrt(static_cast<float>(invocation.head_dim));
  std::vector<float> scores;
  uint64_t total_key_vectors = 0;
  uint64_t total_value_vectors = 0;
  for (size_t row = 0; row < rows; ++row) {
    const size_t allowed =
        static_cast<size_t>(mask.query_position) + row + 1;
    if (allowed > mask.sequence_length) {
      fail("TQ_DECODE_ATTENTION_CPU causal mask exceeds sequence length");
    }
    for (size_t query_head = 0; query_head < invocation.query_heads;
         ++query_head) {
      const size_t kv_head = query_head / groups;
      const float* const q =
          &invocation.query.data[
              (row * invocation.query_heads + query_head) *
              invocation.head_dim];
      PerformanceTimePoint score_started{};
      if (invocation.collect_performance != 0) {
        score_started = PerformanceClock::now();
      }
      scores.assign(allowed, 0.0f);
      float maximum = -std::numeric_limits<float>::infinity();
      for (size_t position = 0; position < allowed; ++position) {
        const std::vector<float> decoded = tq_load_vector_cpu(
            buffer, true, invocation.layer, position, kv_head,
            mask.sequence_length, invocation.k_transform);
        ++total_key_vectors;
        if (position < mask.query_position) {
          ++invocation.metrics->prior_key_vectors;
          fold_checksum(&invocation.metrics->prior_key_checksum,
                        checksum_floats(decoded));
        }
        float dot = 0.0f;
        for (size_t channel = 0; channel < invocation.head_dim; ++channel) {
          dot += q[channel] * decoded[channel];
        }
        scores[position] = dot * scale;
        maximum = std::max(maximum, scores[position]);
      }
      float denominator = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      if (!std::isfinite(denominator) || denominator <= 0.0f) {
        fail("attention softmax denominator is invalid");
      }
      if (invocation.collect_performance != 0) {
        invocation.metrics->score_key_ns = checked_add_u64(
            invocation.metrics->score_key_ns,
            elapsed_ns(score_started, PerformanceClock::now(),
                       "attention score/key"),
            "attention score/key time");
      }

      PerformanceTimePoint value_started{};
      if (invocation.collect_performance != 0) {
        value_started = PerformanceClock::now();
      }
      float* const out =
          &invocation.context.data[
              (row * invocation.query_heads + query_head) *
              invocation.head_dim];
      for (size_t position = 0; position < allowed; ++position) {
        const std::vector<float> decoded = tq_load_vector_cpu(
            buffer, false, invocation.layer, position, kv_head,
            mask.sequence_length, invocation.v_transform);
        ++total_value_vectors;
        if (position < mask.query_position) {
          ++invocation.metrics->prior_value_vectors;
          fold_checksum(&invocation.metrics->prior_value_checksum,
                        checksum_floats(decoded));
        }
        const float probability = scores[position] / denominator;
        for (size_t channel = 0; channel < invocation.head_dim; ++channel) {
          out[channel] += probability * decoded[channel];
        }
      }
      if (invocation.collect_performance != 0) {
        invocation.metrics->value_ns = checked_add_u64(
            invocation.metrics->value_ns,
            elapsed_ns(value_started, PerformanceClock::now(),
                       "attention value"),
            "attention value time");
      }
    }
  }
  for (size_t index = 0; index < query_elements; ++index) {
    if (!std::isfinite(invocation.context.data[index])) {
      fail("attention produced a non-finite output");
    }
  }

  uint64_t expected_prior = 0;
  if (tq_expected_prior_vector_reads(
          mask.query_position, mask.query_rows, invocation.query_heads,
          &expected_prior) != TQ_STATUS_OK) {
    fail("prior KV vector read count exceeds the custom-op ABI");
  }
  if (invocation.metrics->prior_key_vectors != expected_prior ||
      invocation.metrics->prior_value_vectors != expected_prior) {
    fail("prior KV cache was not read exactly once per query head and position");
  }
  uint64_t causal_positions = 0;
  for (size_t row = 0; row < rows; ++row) {
    causal_positions = checked_add_u64(
        causal_positions,
        static_cast<uint64_t>(mask.query_position) + row + 1,
        "causal attention positions");
  }
  const uint64_t expected_total = checked_mul_u64(
      causal_positions, invocation.query_heads,
      "total packed KV vector reads");
  if (total_key_vectors != expected_total ||
      total_value_vectors != expected_total) {
    fail("packed KV cache was not read exactly once per causal key/value");
  }
  const uint64_t vector_bytes =
      buffer.packed_token_bytes + buffer.metadata_token_bytes;
  invocation.metrics->logical_read_bytes = checked_mul_u64(
      checked_add_u64(total_key_vectors, total_value_vectors,
                      "total packed K/V reads"),
      vector_bytes, "attention logical read bytes");
}

// Phase-4 numerical oracle.  Unlike the original two-pass CPU reference above,
// this path never reconstructs a dense [sequence, heads, head_dim] cache and
// never allocates a score vector proportional to sequence length.  It decodes
// one packed K/V vector at a time inside fixed token tiles and folds it directly
// into an online-softmax accumulator.  The invocation still represents one
// complete decoder layer, so every query/KV head is handled by this one call.
void tq_decode_attention_packed_online_cpu_impl(
    const TqDecodeAttentionInvocation& invocation, uint32_t kv_tile_tokens) {
  const size_t query_elements =
      tq_validate_decode_attention_invocation(invocation);
  if (kv_tile_tokens == 0 || kv_tile_tokens > invocation.kv_buffer->max_tokens) {
    fail("packed online attention tile size is invalid");
  }
  const TqKvBufferDescriptor& buffer = *invocation.kv_buffer;
  const TqAttentionMaskDescriptor& mask = invocation.attention_mask;
  const size_t rows = mask.query_rows;
  const size_t groups = invocation.query_heads / invocation.kv_heads;
  const float scale =
      1.0f / std::sqrt(static_cast<float>(invocation.head_dim));

  *invocation.metrics = TqDecodeAttentionMetrics{};
  invocation.metrics->prior_key_checksum = UINT64_C(1469598103934665603);
  invocation.metrics->prior_value_checksum = UINT64_C(1469598103934665603);
  std::fill(invocation.context.data,
            invocation.context.data + query_elements, 0.0f);

  uint64_t total_key_vectors = 0;
  uint64_t total_value_vectors = 0;
  for (size_t row = 0; row < rows; ++row) {
    const size_t allowed =
        static_cast<size_t>(mask.query_position) + row + 1;
    if (allowed > mask.sequence_length) {
      fail("packed online attention causal mask exceeds sequence length");
    }
    for (size_t query_head = 0; query_head < invocation.query_heads;
         ++query_head) {
      const size_t kv_head = query_head / groups;
      const float* const query =
          &invocation.query.data[
              (row * invocation.query_heads + query_head) *
              invocation.head_dim];
      float* const output =
          &invocation.context.data[
              (row * invocation.query_heads + query_head) *
              invocation.head_dim];
      float running_max = -std::numeric_limits<float>::infinity();
      float running_sum = 0.0f;

      for (size_t tile_begin = 0; tile_begin < allowed;
           tile_begin += kv_tile_tokens) {
        const size_t tile_end =
            std::min(allowed, tile_begin + kv_tile_tokens);
        for (size_t position = tile_begin; position < tile_end; ++position) {
          PerformanceTimePoint key_started{};
          if (invocation.collect_performance != 0) {
            key_started = PerformanceClock::now();
          }
          const std::vector<float> key = tq_load_vector_cpu(
              buffer, true, invocation.layer, position, kv_head,
              mask.sequence_length, invocation.k_transform);
          ++total_key_vectors;
          if (position < mask.query_position) {
            ++invocation.metrics->prior_key_vectors;
            fold_checksum(&invocation.metrics->prior_key_checksum,
                          checksum_floats(key));
          }
          float dot = 0.0f;
          for (size_t channel = 0; channel < invocation.head_dim; ++channel) {
            dot += query[channel] * key[channel];
          }
          const float score = dot * scale;
          const float next_max = std::max(running_max, score);
          const float previous_weight = std::isfinite(running_max)
                                            ? std::exp(running_max - next_max)
                                            : 0.0f;
          const float current_weight = std::exp(score - next_max);
          if (invocation.collect_performance != 0) {
            invocation.metrics->score_key_ns = checked_add_u64(
                invocation.metrics->score_key_ns,
                elapsed_ns(key_started, PerformanceClock::now(),
                           "packed online attention score/key"),
                "packed online attention score/key time");
          }

          PerformanceTimePoint value_started{};
          if (invocation.collect_performance != 0) {
            value_started = PerformanceClock::now();
          }
          const std::vector<float> value = tq_load_vector_cpu(
              buffer, false, invocation.layer, position, kv_head,
              mask.sequence_length, invocation.v_transform);
          ++total_value_vectors;
          if (position < mask.query_position) {
            ++invocation.metrics->prior_value_vectors;
            fold_checksum(&invocation.metrics->prior_value_checksum,
                          checksum_floats(value));
          }
          for (size_t channel = 0; channel < invocation.head_dim; ++channel) {
            output[channel] = output[channel] * previous_weight +
                              value[channel] * current_weight;
          }
          running_sum = running_sum * previous_weight + current_weight;
          running_max = next_max;
          if (invocation.collect_performance != 0) {
            invocation.metrics->value_ns = checked_add_u64(
                invocation.metrics->value_ns,
                elapsed_ns(value_started, PerformanceClock::now(),
                           "packed online attention value"),
                "packed online attention value time");
          }
        }
      }
      if (!std::isfinite(running_sum) || running_sum <= 0.0f) {
        fail("packed online attention softmax denominator is invalid");
      }
      for (size_t channel = 0; channel < invocation.head_dim; ++channel) {
        output[channel] /= running_sum;
        if (!std::isfinite(output[channel])) {
          fail("packed online attention produced a non-finite output");
        }
      }
    }
  }

  uint64_t expected_prior = 0;
  if (tq_expected_prior_vector_reads(
          mask.query_position, mask.query_rows, invocation.query_heads,
          &expected_prior) != TQ_STATUS_OK ||
      invocation.metrics->prior_key_vectors != expected_prior ||
      invocation.metrics->prior_value_vectors != expected_prior) {
    fail("packed online attention prior-vector read contract mismatch");
  }
  uint64_t causal_positions = 0;
  for (size_t row = 0; row < rows; ++row) {
    causal_positions = checked_add_u64(
        causal_positions,
        static_cast<uint64_t>(mask.query_position) + row + 1,
        "packed online causal positions");
  }
  const uint64_t expected_total = checked_mul_u64(
      causal_positions, invocation.query_heads,
      "packed online total KV reads");
  if (total_key_vectors != expected_total ||
      total_value_vectors != expected_total) {
    fail("packed online attention did not read each causal K/V exactly once");
  }
  invocation.metrics->logical_read_bytes = checked_mul_u64(
      checked_add_u64(total_key_vectors, total_value_vectors,
                      "packed online total K/V reads"),
      buffer.packed_token_bytes + buffer.metadata_token_bytes,
      "packed online logical read bytes");
}

uint64_t tq_layout_plane_bytes(const TqKvBufferDescriptor& buffer,
                               uint64_t offset, uint64_t layer_stride,
                               uint64_t head_stride, uint32_t token_bytes,
                               const std::string& what) {
  const uint64_t end = tq_plane_end(
      offset, buffer.num_layers, buffer.num_kv_heads, buffer.max_tokens,
      layer_stride, head_stride, token_bytes, what);
  if (end < offset || end > buffer.allocation_bytes) {
    fail(what + " is outside the application KV allocation");
  }
  return end - offset;
}

TqKvPlaneDescriptor tq_make_plane_descriptor(
    uint64_t offset, uint64_t bytes, uint64_t layer_stride,
    uint64_t head_stride, uint32_t token_bytes) {
  TqKvPlaneDescriptor result{};
  result.offset = offset;
  result.bytes = bytes;
  result.layer_stride = layer_stride;
  result.head_stride = head_stride;
  result.token_bytes = token_bytes;
  return result;
}

TqKvLayoutDescriptor tq_make_kv_layout_descriptor(
    const TqKvBufferDescriptor& buffer) {
  validate_tq_kv_buffer_descriptor(buffer);
  const CacheHeader& header = *tq_kv_header(buffer);
  TqKvLayoutDescriptor result{};
  result.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  result.struct_bytes = sizeof(TqKvLayoutDescriptor);
  result.cache_layout_version = header.version;
  result.physical_layout = header.cache_layout;
  result.flags = TQ_KV_LAYOUT_FLAG_SINGLE_ALLOCATION |
                 TQ_KV_LAYOUT_FLAG_CURRENT_PACKED |
                 TQ_KV_LAYOUT_FLAG_PERSISTENT_PLANES |
                 TQ_KV_LAYOUT_FLAG_DIRECT_PACKED_ATTENTION;
  result.token_block_size = 1;
  result.hot_window_tokens = 0;
  result.hot_encoding = 0;
  result.hot_bits = 0;
  result.cold_encoding = buffer.encoding;
  result.cold_bits = buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4 ? 4 : 16;
  result.persistent_plane_count =
      buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4 ? 4 : 2;
  result.allocation_identity = buffer.allocation_identity;
  result.allocation_bytes = buffer.allocation_bytes;
  result.packed_k = tq_make_plane_descriptor(
      buffer.packed_k_offset,
      tq_layout_plane_bytes(buffer, buffer.packed_k_offset,
                            buffer.packed_layer_stride,
                            buffer.packed_head_stride,
                            buffer.packed_token_bytes, "packed K registration plane"),
      buffer.packed_layer_stride, buffer.packed_head_stride,
      buffer.packed_token_bytes);
  result.packed_v = tq_make_plane_descriptor(
      buffer.packed_v_offset,
      tq_layout_plane_bytes(buffer, buffer.packed_v_offset,
                            buffer.packed_layer_stride,
                            buffer.packed_head_stride,
                            buffer.packed_token_bytes, "packed V registration plane"),
      buffer.packed_layer_stride, buffer.packed_head_stride,
      buffer.packed_token_bytes);
  if (buffer.encoding == TQ_KV_ENCODING_TURBOQUANT4) {
    result.k_metadata = tq_make_plane_descriptor(
        buffer.k_metadata_offset,
        tq_layout_plane_bytes(buffer, buffer.k_metadata_offset,
                              buffer.metadata_layer_stride,
                              buffer.metadata_head_stride,
                              buffer.metadata_token_bytes,
                              "K metadata registration plane"),
        buffer.metadata_layer_stride, buffer.metadata_head_stride,
        buffer.metadata_token_bytes);
    result.v_metadata = tq_make_plane_descriptor(
        buffer.v_metadata_offset,
        tq_layout_plane_bytes(buffer, buffer.v_metadata_offset,
                              buffer.metadata_layer_stride,
                              buffer.metadata_head_stride,
                              buffer.metadata_token_bytes,
                              "V metadata registration plane"),
        buffer.metadata_layer_stride, buffer.metadata_head_stride,
        buffer.metadata_token_bytes);
  }
  return result;
}

TqAttentionExecutionDescriptor tq_make_attention_execution_descriptor(
    const TqDecodeAttentionInvocation& invocation, uint32_t kv_tile_tokens) {
  tq_validate_decode_attention_invocation(invocation);
  if (kv_tile_tokens == 0 || kv_tile_tokens > invocation.kv_buffer->max_tokens) {
    fail("attention KV tile size is invalid");
  }
  TqAttentionExecutionDescriptor result{};
  result.struct_version = TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION;
  result.struct_bytes = sizeof(TqAttentionExecutionDescriptor);
  result.dispatch_granularity = TQ_ATTENTION_DISPATCH_ONE_LAYER_ALL_HEADS;
  result.kv_access = TQ_ATTENTION_KV_ACCESS_DIRECT_PACKED_TILES;
  result.softmax_algorithm = TQ_ATTENTION_SOFTMAX_ONLINE;
  result.graph_executes_per_layer = 1;
  result.query_tile_rows = invocation.attention_mask.query_rows;
  result.kv_tile_tokens = kv_tile_tokens;
  result.query_heads = invocation.query_heads;
  result.kv_heads = invocation.kv_heads;
  result.head_dim = invocation.head_dim;
  result.max_sequence_length = invocation.kv_buffer->max_tokens;
  result.dense_kv_materialization_bytes = 0;
  return result;
}

template <typename Descriptor>
void tq_store_versioned_descriptor(const Descriptor& result,
                                    uint32_t supported_version,
                                    uint32_t version_bytes,
                                    Descriptor* destination,
                                    const char* name) {
  if (destination == nullptr) fail(std::string(name) + " is null");
  // Capture the in/out request header before writing anything.  Every failure
  // path leaves the caller-owned buffer byte-identical.
  const uint32_t requested_version = destination->struct_version;
  const uint32_t caller_bytes = destination->struct_bytes;
  if (requested_version != supported_version) {
    fail(std::string(name) + " requests an unsupported struct_version");
  }
  if (caller_bytes < version_bytes) {
    fail(std::string(name) + " struct_bytes is smaller than version 1");
  }
  const size_t copy_bytes = std::min(
      static_cast<size_t>(caller_bytes), sizeof(Descriptor));
  std::memcpy(destination, &result, copy_bytes);
}

std::string three_digits(size_t value) {
  std::ostringstream text;
  text << std::setfill('0') << std::setw(3) << value;
  return text.str();
}

struct GraphSpec {
  std::string prefix;
  size_t context = 0;
  std::string name;
  std::string input_name;
  std::string output_name;
  uint32_t input_dtype = kQnnUfixedPoint16;
  uint32_t output_dtype = kQnnUfixedPoint16;
  std::string numeric_format = "fixed_point";
  float input_scale = 0.0f;
  int32_t input_offset = 0;
  float output_scale = 0.0f;
  int32_t output_offset = 0;
  size_t input_rows = 0;
  size_t input_features = 0;
  size_t output_features = 0;
};

struct QnnGroupPerformance {
  uint64_t calls = 0;
  uint64_t prepare_ns = 0;
  uint64_t execute_ns = 0;
  uint64_t recover_ns = 0;
  uint64_t native_input_bytes = 0;
  uint64_t native_output_bytes = 0;
};

struct QnnPerformance {
  QnnGroupPerformance projection;
  QnnGroupPerformance mlp;
  QnnGroupPerformance lm_head;
};

struct A16Saturation {
  uint64_t input_low = 0;
  uint64_t input_high = 0;
  uint64_t output_low = 0;
  uint64_t output_high = 0;
};

QnnGroupPerformance performance_delta(const QnnGroupPerformance& after,
                                      const QnnGroupPerformance& before,
                                      const std::string& what) {
  return QnnGroupPerformance{
      checked_difference_u64(after.calls, before.calls, what + " calls"),
      checked_difference_u64(after.prepare_ns, before.prepare_ns, what + " prepare"),
      checked_difference_u64(after.execute_ns, before.execute_ns, what + " execute"),
      checked_difference_u64(after.recover_ns, before.recover_ns, what + " recover"),
      checked_difference_u64(after.native_input_bytes, before.native_input_bytes,
                             what + " input bytes"),
      checked_difference_u64(after.native_output_bytes, before.native_output_bytes,
                             what + " output bytes")};
}

QnnPerformance performance_delta(const QnnPerformance& after,
                                 const QnnPerformance& before) {
  return QnnPerformance{
      performance_delta(after.projection, before.projection, "projection"),
      performance_delta(after.mlp, before.mlp, "mlp"),
      performance_delta(after.lm_head, before.lm_head, "lm_head")};
}

GraphSpec read_graph_spec(const Plan& plan, const std::string& prefix) {
  GraphSpec result;
  result.prefix = prefix;
  result.context = plan.size_value(prefix + ".context");
  result.name = plan.get(prefix + ".name");
  result.input_dtype = static_cast<uint32_t>(plan.size_value(prefix + ".input_dtype"));
  result.output_dtype = static_cast<uint32_t>(plan.size_value(prefix + ".output_dtype"));
  if (plan.has(prefix + ".numeric_format")) {
    result.numeric_format = plan.get(prefix + ".numeric_format");
  }
  if (result.numeric_format == "fixed_point") {
    result.input_scale = plan.float_value(prefix + ".input_scale");
    result.input_offset = plan.int32_value(prefix + ".input_offset");
    result.output_scale = plan.float_value(prefix + ".output_scale");
    result.output_offset = plan.int32_value(prefix + ".output_offset");
  } else if (result.numeric_format != "fp16") {
    fail(prefix + " has an unsupported numeric format");
  }
  result.input_rows = plan.size_value(prefix + ".input_rows");
  result.input_features = plan.size_value(prefix + ".input_features");
  result.output_features = plan.size_value(prefix + ".output_features");
  if (plan.has(prefix + ".input_name")) result.input_name = plan.get(prefix + ".input_name");
  if (plan.has(prefix + ".output_name")) result.output_name = plan.get(prefix + ".output_name");
  if ((result.numeric_format == "fixed_point" &&
       (result.input_scale <= 0.0f || result.output_scale <= 0.0f)) ||
      result.input_rows == 0 || result.input_features == 0 || result.output_features == 0) {
    fail(prefix + " has invalid quantization or shape metadata");
  }
  const uint32_t expected_dtype =
      result.numeric_format == "fp16" ? kQnnFloat16 : kQnnUfixedPoint16;
  if (result.input_dtype != expected_dtype || result.output_dtype != expected_dtype) {
    fail(prefix + " graph dtype does not match its numeric format");
  }
  return result;
}

struct LayerGraphSpecs {
  GraphSpec q;
  GraphSpec k;
  GraphSpec v;
  GraphSpec o;
  GraphSpec gate;
  GraphSpec up;
  GraphSpec down;
};

class ResidentContext {
 public:
  ResidentContext() = default;
  explicit ResidentContext(std::string path) : path_(std::move(path)) {
    fd_ = open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd_ < 0) {
      fail("cannot open persistent context binary " + path_ + ": " +
           std::strerror(errno));
    }
    struct stat status {};
    if (fstat(fd_, &status) != 0) {
      const int saved_errno = errno;
      reset();
      fail("cannot stat persistent context binary " + path_ + ": " +
           std::strerror(saved_errno));
    }
    if (!S_ISREG(status.st_mode) || status.st_size <= 0 ||
        static_cast<uint64_t>(status.st_size) >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      reset();
      fail("persistent context binary is not a non-empty regular file " + path_);
    }
    bytes_ = static_cast<size_t>(status.st_size);
    mapping_ = static_cast<uint8_t*>(
        mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd_, 0));
    const int mmap_errno = errno;
    if (mapping_ == MAP_FAILED) {
      mapping_ = nullptr;
      reset();
      fail("cannot mmap persistent context binary " + path_ + ": " +
           std::strerror(mmap_errno));
    }
  }

  ResidentContext(const ResidentContext&) = delete;
  ResidentContext& operator=(const ResidentContext&) = delete;
  ResidentContext(ResidentContext&& other) noexcept { move_from(std::move(other)); }
  ResidentContext& operator=(ResidentContext&& other) noexcept {
    if (this != &other) {
      reset();
      move_from(std::move(other));
    }
    return *this;
  }
  ~ResidentContext() { reset(); }

  const std::string& path() const { return path_; }
  uint8_t* data() { return mapping_; }
  const uint8_t* data() const { return mapping_; }
  size_t size() const { return bytes_; }

  uint64_t marker() const {
    if (mapping_ == nullptr || bytes_ == 0) fail("persistent context mapping is empty");
    return static_cast<uint64_t>(bytes_) +
           static_cast<uint64_t>(mapping_[0]) +
           (static_cast<uint64_t>(mapping_[bytes_ - 1]) << 8);
  }

  void discard_clean_pages() const {
    if (mapping_ == nullptr || bytes_ == 0 ||
        madvise(mapping_, bytes_, MADV_DONTNEED) != 0) {
      fail("cannot release clean persistent context pages for " + path_ + ": " +
           std::strerror(errno));
    }
  }

 private:
  void move_from(ResidentContext&& other) noexcept {
    path_ = std::move(other.path_);
    mapping_ = other.mapping_;
    bytes_ = other.bytes_;
    fd_ = other.fd_;
    other.mapping_ = nullptr;
    other.bytes_ = 0;
    other.fd_ = -1;
  }

  void reset() noexcept {
    if (mapping_ != nullptr) {
      munmap(mapping_, bytes_);
      mapping_ = nullptr;
      bytes_ = 0;
    }
    if (fd_ >= 0) {
      close(fd_);
      fd_ = -1;
    }
  }

  std::string path_;
  uint8_t* mapping_ = nullptr;
  size_t bytes_ = 0;
  int fd_ = -1;
};

struct TensorMetadata {
  Qnn_TensorVersion_t version = QNN_TENSOR_VERSION_UNDEFINED;
  uint32_t id = 0;
  std::string name;
  Qnn_TensorType_t type = QNN_TENSOR_TYPE_UNDEFINED;
  Qnn_TensorDataFormat_t data_format = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
  Qnn_DataType_t data_type = QNN_DATATYPE_UNDEFINED;
  Qnn_Definition_t encoding_definition = QNN_DEFINITION_UNDEFINED;
  Qnn_QuantizationEncoding_t quantization_encoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
  float scale = 0.0f;
  int32_t offset = 0;
  std::vector<uint32_t> dimensions;
};

TensorMetadata copy_tensor_metadata(const Qnn_Tensor_t& tensor) {
  TensorMetadata result;
  result.version = tensor.version;
  const auto copy_static_fields = [&result](const auto& value) {
    result.id = value.id;
    if (value.name == nullptr) fail("QNN tensor metadata has no name");
    result.name = value.name;
    result.type = value.type;
    result.data_format = value.dataFormat;
    result.data_type = value.dataType;
    result.encoding_definition = value.quantizeParams.encodingDefinition;
    result.quantization_encoding = value.quantizeParams.quantizationEncoding;
    if (result.data_type == static_cast<Qnn_DataType_t>(kQnnUfixedPoint16)) {
      if (result.quantization_encoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        fail("fixed-point full-model graph I/O requires scale/offset encoding");
      }
      result.scale = value.quantizeParams.scaleOffsetEncoding.scale;
      result.offset = value.quantizeParams.scaleOffsetEncoding.offset;
      if (!(result.scale > 0.0f) || !std::isfinite(result.scale)) {
        fail("QNN tensor has an invalid scale");
      }
    } else if (result.data_type != static_cast<Qnn_DataType_t>(kQnnFloat16)) {
      fail("full-model graph I/O must be uFxp16 or IEEE float16");
    }
    if (value.rank == 0 || value.dimensions == nullptr) {
      fail("QNN tensor has no dimensions");
    }
    result.dimensions.assign(value.dimensions, value.dimensions + value.rank);
  };
  if (tensor.version == QNN_TENSOR_VERSION_1) {
    copy_static_fields(tensor.v1);
  } else if (tensor.version == QNN_TENSOR_VERSION_2) {
    if (tensor.v2.isDynamicDimensions != nullptr) {
      for (uint32_t index = 0; index < tensor.v2.rank; ++index) {
        if (tensor.v2.isDynamicDimensions[index] != 0) {
          fail("dynamic QNN graph tensors are not supported by the fixed Phase-2 runner");
        }
      }
    }
    copy_static_fields(tensor.v2);
  } else {
    fail("unsupported QNN tensor metadata version");
  }
  return result;
}

Qnn_Tensor_t make_client_tensor(const TensorMetadata& metadata, void* data, uint64_t bytes) {
  if (bytes > std::numeric_limits<uint32_t>::max()) {
    fail("native QNN client buffer exceeds Qnn_ClientBuffer_t::dataSize");
  }
  const uint32_t client_bytes = static_cast<uint32_t>(bytes);
  Qnn_Tensor_t tensor = QNN_TENSOR_INIT;
  tensor.version = metadata.version;
  Qnn_QuantizeParams_t quant = QNN_QUANTIZE_PARAMS_INIT;
  if (metadata.data_type == static_cast<Qnn_DataType_t>(kQnnUfixedPoint16)) {
    quant.encodingDefinition = metadata.encoding_definition;
    quant.quantizationEncoding = metadata.quantization_encoding;
    quant.scaleOffsetEncoding.scale = metadata.scale;
    quant.scaleOffsetEncoding.offset = metadata.offset;
  }
  if (metadata.version == QNN_TENSOR_VERSION_1) {
    tensor.v1 = QNN_TENSOR_V1_INIT;
    tensor.v1.id = metadata.id;
    tensor.v1.name = metadata.name.c_str();
    tensor.v1.type = metadata.type;
    tensor.v1.dataFormat = metadata.data_format;
    tensor.v1.dataType = metadata.data_type;
    tensor.v1.quantizeParams = quant;
    tensor.v1.rank = static_cast<uint32_t>(metadata.dimensions.size());
    tensor.v1.dimensions = const_cast<uint32_t*>(metadata.dimensions.data());
    tensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    tensor.v1.clientBuf.data = data;
    tensor.v1.clientBuf.dataSize = client_bytes;
  } else if (metadata.version == QNN_TENSOR_VERSION_2) {
    tensor.v2 = QNN_TENSOR_V2_INIT;
    tensor.v2.id = metadata.id;
    tensor.v2.name = metadata.name.c_str();
    tensor.v2.type = metadata.type;
    tensor.v2.dataFormat = metadata.data_format;
    tensor.v2.dataType = metadata.data_type;
    tensor.v2.quantizeParams = quant;
    tensor.v2.rank = static_cast<uint32_t>(metadata.dimensions.size());
    tensor.v2.dimensions = const_cast<uint32_t*>(metadata.dimensions.data());
    tensor.v2.memType = QNN_TENSORMEMTYPE_RAW;
    tensor.v2.clientBuf.data = data;
    tensor.v2.clientBuf.dataSize = client_bytes;
  } else {
    fail("unsupported QNN tensor version while creating client tensor");
  }
  return tensor;
}

Qnn_Tensor_t make_memhandle_tensor(const TensorMetadata& metadata,
                                   Qnn_MemHandle_t handle) {
  if (handle == nullptr) fail("native QNN memhandle is null");
  Qnn_Tensor_t tensor = make_client_tensor(metadata, nullptr, 0);
  if (metadata.version == QNN_TENSOR_VERSION_1) {
    tensor.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor.v1.memHandle = handle;
  } else if (metadata.version == QNN_TENSOR_VERSION_2) {
    tensor.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    tensor.v2.memHandle = handle;
  } else {
    fail("unsupported QNN tensor version while binding a memhandle");
  }
  return tensor;
}

struct GraphMetadata {
  std::string name;
  TensorMetadata input;
  TensorMetadata output;
  Qnn_GraphHandle_t handle = nullptr;
};

struct LoadedContext {
  ResidentContext resident;
  Qnn_ContextHandle_t handle = nullptr;
  std::vector<GraphMetadata> graphs;
  std::unordered_map<std::string, size_t> graph_by_name;
  std::vector<std::string> retention_names;
  std::vector<const char*> retention_order;
};

class AlignedU16 {
 public:
  explicit AlignedU16(size_t count) : count_(count) {
    const size_t bytes = checked_mul(count, sizeof(uint16_t), "native QNN buffer");
    if (posix_memalign(reinterpret_cast<void**>(&data_), kCacheAlignment, bytes) != 0 ||
        data_ == nullptr) {
      fail("failed allocating aligned native QNN buffer");
    }
    std::memset(data_, 0, bytes);
  }
  AlignedU16(const AlignedU16&) = delete;
  AlignedU16& operator=(const AlignedU16&) = delete;
  ~AlignedU16() { free(data_); }
  uint16_t* data() { return data_; }
  const uint16_t* data() const { return data_; }
  size_t size() const { return count_; }
  uint64_t bytes() const { return checked_mul(count_, sizeof(uint16_t), "native QNN buffer"); }

 private:
  uint16_t* data_ = nullptr;
  size_t count_ = 0;
};

using GetQnnProviders = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
using GetQnnSystemProviders = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);

std::string qnn_error(Qnn_ErrorHandle_t error) {
  return std::to_string(static_cast<unsigned long long>(error));
}

const QnnSystemContext_GraphInfo_t* binary_graphs(
    const QnnSystemContext_BinaryInfo_t& info, uint32_t* count) {
  if (info.version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
    *count = info.contextBinaryInfoV1.numGraphs;
    return info.contextBinaryInfoV1.graphs;
  }
  if (info.version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
    *count = info.contextBinaryInfoV2.numGraphs;
    return info.contextBinaryInfoV2.graphs;
  }
  if (info.version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
    *count = info.contextBinaryInfoV3.numGraphs;
    return info.contextBinaryInfoV3.graphs;
  }
  fail("unsupported QNN context binary metadata version");
}

const char* graph_info(const QnnSystemContext_GraphInfo_t& graph, uint32_t* inputs,
                       Qnn_Tensor_t** input_tensors, uint32_t* outputs,
                       Qnn_Tensor_t** output_tensors) {
  if (graph.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
    *inputs = graph.graphInfoV1.numGraphInputs;
    *input_tensors = graph.graphInfoV1.graphInputs;
    *outputs = graph.graphInfoV1.numGraphOutputs;
    *output_tensors = graph.graphInfoV1.graphOutputs;
    return graph.graphInfoV1.graphName;
  }
  if (graph.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
    *inputs = graph.graphInfoV2.numGraphInputs;
    *input_tensors = graph.graphInfoV2.graphInputs;
    *outputs = graph.graphInfoV2.numGraphOutputs;
    *output_tensors = graph.graphInfoV2.graphOutputs;
    return graph.graphInfoV2.graphName;
  }
  if (graph.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
    *inputs = graph.graphInfoV3.numGraphInputs;
    *input_tensors = graph.graphInfoV3.graphInputs;
    *outputs = graph.graphInfoV3.numGraphOutputs;
    *output_tensors = graph.graphInfoV3.graphOutputs;
    return graph.graphInfoV3.graphName;
  }
  fail("unsupported QNN graph metadata version");
}

class QnnRuntime {
 public:
  QnnRuntime(const std::string& backend_path, const std::string& system_path,
             bool performance)
      : performance_(performance) {
    try {
      backend_library_ = dlopen(backend_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (backend_library_ == nullptr) fail("cannot dlopen QNN backend: " + dl_error());
      system_library_ = dlopen(system_path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (system_library_ == nullptr) fail("cannot dlopen QNN system library: " + dl_error());
      load_interfaces();
      require_context_switching_capabilities();
      const Qnn_ErrorHandle_t backend_error =
          qnn_->QNN_INTERFACE_VER_NAME.backendCreate(nullptr, nullptr, &backend_);
      if (backend_error != QNN_SUCCESS) {
        fail("QNN backendCreate failed: " + qnn_error(backend_error));
      }
      const Qnn_ErrorHandle_t device_error =
          qnn_->QNN_INTERFACE_VER_NAME.deviceCreate(nullptr, nullptr, &device_);
      if (device_error != QNN_SUCCESS) {
        fail("QNN deviceCreate failed: " + qnn_error(device_error));
      }
      std::cout << "QNN_RUNTIME_READY backend_create=1 device_create=1 pid=" << getpid()
                << '\n';
    } catch (...) {
      cleanup();
      throw;
    }
  }

  QnnRuntime(const QnnRuntime&) = delete;
  QnnRuntime& operator=(const QnnRuntime&) = delete;
  ~QnnRuntime() { cleanup(); }

  void load_contexts(std::vector<ResidentContext>&& residents) {
    contexts_.reserve(residents.size());
    uint32_t eligible_context = 0;
    for (size_t index = 0; index < residents.size(); ++index) {
      LoadedContext context;
      try {
        context.resident = std::move(residents[index]);
        inspect_context(&context);
        QnnContext_Config_t memory_limit = QNN_CONTEXT_CONFIG_INIT;
        memory_limit.option = QNN_CONTEXT_CONFIG_MEMORY_LIMIT_HINT;
        memory_limit.memoryLimitHint = kContextMemoryLimitMb;
        QnnContext_Config_t persistent_binary = QNN_CONTEXT_CONFIG_INIT;
        persistent_binary.option = QNN_CONTEXT_CONFIG_PERSISTENT_BINARY;
        persistent_binary.isPersistentBinary = 1;
        auto& retention_names = context.retention_names;
        bool decode = false;
        for (const auto& graph : context.graphs) {
          retention_names.push_back(graph.name);
          decode = decode || graph.name.find("tq_decode_") == 0;
        }
        const bool eligible = !tqresidency::policy.decode_only || decode;
        context.retention_order = tqresidency::select(retention_names, decode, eligible_context);
        const auto& retained = context.retention_order;
        if (eligible) ++eligible_context;
        QnnContext_Config_t retention = QNN_CONTEXT_CONFIG_INIT;
        retention.option = QNN_CONTEXT_CONFIG_GRAPH_RETENTION_ORDER;
        retention.graphRetentionOrder = retained.data();
        const QnnContext_Config_t* context_configs[] = {
            &memory_limit, &persistent_binary, retained.size() > 1 ? &retention : nullptr, nullptr};
        const Qnn_ErrorHandle_t create_error =
            qnn_->QNN_INTERFACE_VER_NAME.contextCreateFromBinary(
                backend_, device_, context_configs, context.resident.data(),
                context.resident.size(), &context.handle, nullptr);
        if (create_error != QNN_SUCCESS) {
          fail("contextCreateFromBinary failed for shard " + std::to_string(index) + ": " +
               qnn_error(create_error));
        }
        std::cout << "GRAPH_RETENTION owner=linear shard=" << index << " decode=" << decode
                  << " requested_graphs=" << retained.size() - 1 << " pid=" << getpid() << '\n';
        for (GraphMetadata& graph : context.graphs) {
          const Qnn_ErrorHandle_t retrieve_error =
              qnn_->QNN_INTERFACE_VER_NAME.graphRetrieve(context.handle, graph.name.c_str(),
                                                         &graph.handle);
          if (retrieve_error != QNN_SUCCESS || graph.handle == nullptr) {
            fail("graphRetrieve failed for " + graph.name + ": " + qnn_error(retrieve_error));
          }
        }
        // QAIRT's HTP graph-switching contract requires this mapping to remain
        // alive, but explicitly recommends dropping its clean pages after
        // deserialization so unloaded graphs do not inflate sustained RSS.
        context.resident.discard_clean_pages();
        std::cout << "QNN_CONTEXT_BINARY_MMAP shard=" << index
                  << " bytes=" << context.resident.size()
                  << " advice=dontneed pid=" << getpid() << '\n';
        contexts_.push_back(std::move(context));
        context.handle = nullptr;
        const LoadedContext& loaded = contexts_.back();
        std::cout << "QNN_CONTEXT_CONFIG shard=" << index
                  << " persistent_binary=1 memory_limit_hint_mb=" << kContextMemoryLimitMb
                  << " pid=" << getpid() << '\n';
        std::cout << "QNN_CONTEXT_READY shard=" << index
                  << " graphs=" << loaded.graphs.size()
                  << " pid=" << getpid() << '\n';
      } catch (...) {
        if (context.handle != nullptr) {
          qnn_->QNN_INTERFACE_VER_NAME.contextFree(context.handle, nullptr);
          context.handle = nullptr;
        }
        throw;
      }
    }
  }

  void validate_graph_inventory(const std::vector<const GraphSpec*>& specs) const {
    std::unordered_set<std::string> referenced;
    for (const GraphSpec* spec : specs) {
      const GraphMetadata& graph = find_graph(*spec);
      validate_graph(*spec, graph);
      const std::string identity = std::to_string(spec->context) + ":" + spec->name;
      if (!referenced.insert(identity).second) fail("graph is referenced more than once: " + identity);
    }
    size_t inventory = 0;
    for (size_t context_index = 0; context_index < contexts_.size(); ++context_index) {
      for (const GraphMetadata& graph : contexts_[context_index].graphs) {
        ++inventory;
        const std::string identity = std::to_string(context_index) + ":" + graph.name;
        if (referenced.find(identity) == referenced.end()) {
          fail("unreferenced graph in resident context: " + identity);
        }
      }
    }
    if (inventory != specs.size()) fail("QNN graph inventory size does not match plan");
    graph_count_ = inventory;
  }

  std::vector<float> execute(const GraphSpec& spec, const std::vector<float>& input,
                             const std::string& step, const std::string& layer,
                             const std::string& operation) {
    const GraphMetadata& graph = find_graph(spec);
    validate_graph(spec, graph);
    const size_t input_count = checked_product(
        {spec.input_rows, spec.input_features}, spec.prefix + " input");
    const size_t output_count = checked_product(
        {spec.input_rows, spec.output_features}, spec.prefix + " output");
    if (input.size() != input_count) fail(spec.prefix + " input element count mismatch");
    PerformanceTimePoint prepare_started{};
    if (performance_) prepare_started = PerformanceClock::now();
    AlignedU16 native_input(input_count);
    AlignedU16 native_output(output_count);
    std::vector<float> row_restore(spec.input_rows, 1.0f);
    A16Saturation local_saturation;
    if (spec.numeric_format == "fp16") {
      for (size_t index = 0; index < input_count; ++index) {
        if (!std::isfinite(input[index])) {
          fail(spec.prefix + " received a non-finite input");
        }
        native_input.data()[index] = float_to_half(input[index]);
      }
    } else {
      for (size_t row = 0; row < spec.input_rows; ++row) {
        const size_t base = row * spec.input_features;
        float absmax = 0.0f;
        for (size_t feature = 0; feature < spec.input_features; ++feature) {
          const float value = input[base + feature];
          if (!std::isfinite(value)) fail(spec.prefix + " received a non-finite input");
          absmax = std::max(absmax, std::abs(value));
        }
        const float restore = absmax > 0.0f ? absmax : 1.0f;
        row_restore[row] = restore;
        for (size_t feature = 0; feature < spec.input_features; ++feature) {
          const size_t index = base + feature;
          const double normalized =
              static_cast<double>(input[index]) / static_cast<double>(restore);
          const double transformed = normalized / graph.input.scale -
                                     static_cast<double>(graph.input.offset);
          if (transformed < 0.0) {
            ++local_saturation.input_low;
          } else if (transformed > 65535.0) {
            ++local_saturation.input_high;
          }
          const double bounded = std::max(0.0, std::min(65535.0, transformed));
          native_input.data()[index] = static_cast<uint16_t>(std::round(bounded));
        }
      }
    }
    Qnn_Tensor_t input_tensor = make_client_tensor(
        graph.input, native_input.data(), native_input.bytes());
    Qnn_Tensor_t output_tensor = make_client_tensor(
        graph.output, native_output.data(), native_output.bytes());
    uint64_t prepare_ns = 0;
    if (performance_) {
      const PerformanceTimePoint prepare_finished = PerformanceClock::now();
      prepare_ns = elapsed_ns(
          prepare_started, prepare_finished, spec.prefix + " QNN prepare");
    }
    const auto started = std::chrono::steady_clock::now();
    const Qnn_ErrorHandle_t execute_error = qnn_->QNN_INTERFACE_VER_NAME.graphExecute(
        graph.handle, &input_tensor, 1, &output_tensor, 1, nullptr, nullptr);
    if (execute_error != QNN_SUCCESS) {
      fail("graphExecute failed for " + spec.name + ": " + qnn_error(execute_error));
    }
    const PerformanceTimePoint execute_finished = PerformanceClock::now();
    const double milliseconds = std::chrono::duration<double, std::milli>(
                                    execute_finished - started)
                                    .count();
    const uint64_t execute_ns =
        performance_ ? elapsed_ns(started, execute_finished, spec.prefix + " graphExecute") : 0;
    PerformanceTimePoint recover_started{};
    if (performance_) recover_started = PerformanceClock::now();
    std::vector<float> output(output_count);
    if (spec.numeric_format == "fp16") {
      for (size_t index = 0; index < output_count; ++index) {
        output[index] = half_to_float(native_output.data()[index]);
        if (!std::isfinite(output[index])) {
          fail(spec.prefix + " produced a non-finite FP16 output");
        }
      }
    } else {
      for (size_t row = 0; row < spec.input_rows; ++row) {
        const size_t base = row * spec.output_features;
        for (size_t feature = 0; feature < spec.output_features; ++feature) {
          const size_t index = base + feature;
          const uint16_t quantized = native_output.data()[index];
          if (quantized == 0) {
            ++local_saturation.output_low;
          } else if (quantized == std::numeric_limits<uint16_t>::max()) {
            ++local_saturation.output_high;
          }
          output[index] =
              (static_cast<float>(quantized) +
               static_cast<float>(graph.output.offset)) *
              graph.output.scale * row_restore[row];
          if (!std::isfinite(output[index])) {
            fail(spec.prefix + " produced a non-finite output");
          }
        }
      }
    }
    if (spec.numeric_format == "fixed_point") {
      saturation_.input_low = checked_add_u64(
          saturation_.input_low, local_saturation.input_low, "A16 input-low saturation");
      saturation_.input_high = checked_add_u64(
          saturation_.input_high, local_saturation.input_high, "A16 input-high saturation");
      saturation_.output_low = checked_add_u64(
          saturation_.output_low, local_saturation.output_low, "A16 output-low saturation");
      saturation_.output_high = checked_add_u64(
          saturation_.output_high, local_saturation.output_high, "A16 output-high saturation");
      if (local_saturation.input_low != 0 || local_saturation.input_high != 0 ||
          local_saturation.output_low != 0 || local_saturation.output_high != 0) {
        std::cout << "A16_SATURATION step=" << step << " layer=" << layer
                  << " op=" << operation << " graph=" << graph.name
                  << " input_low=" << local_saturation.input_low
                  << " input_high=" << local_saturation.input_high
                  << " output_low=" << local_saturation.output_low
                  << " output_high=" << local_saturation.output_high
                  << " pid=" << getpid() << '\n';
      }
    }
    if (performance_) {
      const PerformanceTimePoint recover_finished = PerformanceClock::now();
      QnnGroupPerformance* const group = performance_group(operation);
      const uint64_t recover_ns = elapsed_ns(
          recover_started, recover_finished, spec.prefix + " QNN recover");
      group->calls = checked_add_u64(group->calls, UINT64_C(1), "QNN group calls");
      group->prepare_ns = checked_add_u64(
          group->prepare_ns, prepare_ns, "QNN group prepare time");
      group->execute_ns = checked_add_u64(
          group->execute_ns, execute_ns, "QNN group execute time");
      group->recover_ns = checked_add_u64(
          group->recover_ns, recover_ns, "QNN group recover time");
      group->native_input_bytes = checked_add_u64(
          group->native_input_bytes, native_input.bytes(), "QNN native input bytes");
      group->native_output_bytes = checked_add_u64(
          group->native_output_bytes, native_output.bytes(), "QNN native output bytes");
    }
    ++execute_count_;
    if (!performance_) {
      std::cout << "HTP_GRAPH step=" << step << " layer=" << layer << " op=" << operation
                << " graph=" << graph.name << " pid=" << getpid() << '\n';
      std::cout << "HTP_TIMING step=" << step << " graph=" << graph.name
                << " context=" << spec.context << " milliseconds=" << milliseconds
                << " pid=" << getpid() << '\n';
    }
    return output;
  }

  // Register one FP16 graph's input/output regions from the Phase-5 rpcmem
  // workspace.  Registration is performed once before the first decoder
  // execute; execute_resident() only selects these handles.
  void prepare_resident(const GraphSpec& spec,
                        const TqDecoderWorkspaceDescriptor& workspace,
                        const TqDecoderResidentTensor& input,
                        const TqDecoderResidentTensor& output) {
    const GraphMetadata& graph = find_graph(spec);
    validate_graph(spec, graph);
    if (spec.numeric_format != "fp16" ||
        input.data_type != TQ_DECODER_TENSOR_FLOAT16 ||
        output.data_type != TQ_DECODER_TENSOR_FLOAT16 ||
        input.element_count != checked_product(
            {spec.input_rows, spec.input_features}, spec.prefix + " resident input") ||
        output.element_count != checked_product(
            {spec.input_rows, spec.output_features}, spec.prefix + " resident output") ||
        workspace.allocation_base == nullptr || workspace.allocation_bytes == 0 ||
        input.offset > workspace.allocation_bytes ||
        input.bytes > workspace.allocation_bytes - input.offset ||
        output.offset > workspace.allocation_bytes ||
        output.bytes > workspace.allocation_bytes - output.offset) {
      fail(spec.prefix + " is incompatible with the FP16 resident workspace");
    }
    if (resident_bindings_.count(spec.prefix) != 0) {
      fail(spec.prefix + " resident graph was registered more than once");
    }
    if (!ensure_kv_rpcmem()) {
      fail("Phase-5 resident graph requires libcdsprpc rpcmem helpers");
    }
    const int fd = g_kv_rpc_to_fd(workspace.allocation_base);
    if (fd < 0) fail("rpcmem_to_fd failed for the Phase-5 workspace");
    ResidentGraphBinding binding;
    binding.context = spec.context;
    binding.input = resident_region_handle(
        spec.context, fd, workspace.allocation_bytes, input.offset,
        graph.input, spec.prefix + " input");
    binding.output = resident_region_handle(
        spec.context, fd, workspace.allocation_bytes, output.offset,
        graph.output, spec.prefix + " output");
    resident_bindings_.emplace(spec.prefix, binding);
    resident_workspace_identity_ = workspace.allocation_identity;
  }

  void execute_resident(const GraphSpec& spec, const std::string& step,
                        const std::string& layer,
                        const std::string& operation) {
    const GraphMetadata& graph = find_graph(spec);
    validate_graph(spec, graph);
    const auto found = resident_bindings_.find(spec.prefix);
    if (found == resident_bindings_.end() || found->second.input == nullptr ||
        found->second.output == nullptr) {
      fail(spec.prefix + " resident graph was not prepared");
    }
    Qnn_Tensor_t input = make_memhandle_tensor(graph.input, found->second.input);
    Qnn_Tensor_t output = make_memhandle_tensor(graph.output, found->second.output);
    const PerformanceTimePoint started = PerformanceClock::now();
    const Qnn_ErrorHandle_t status = qnn_->QNN_INTERFACE_VER_NAME.graphExecute(
        graph.handle, &input, 1, &output, 1, nullptr, nullptr);
    const PerformanceTimePoint finished = PerformanceClock::now();
    if (status != QNN_SUCCESS) {
      fail("resident graphExecute failed for " + spec.name + ": " +
           qnn_error(status));
    }
    // Resident chunk/PPL runs deliberately keep --performance disabled to
    // retain correctness outputs. Their QNN timings must still include every
    // native FC, not just the separately instrumented custom-op adapters.
    const uint64_t execute_ns =
        elapsed_ns(started, finished, spec.prefix + " resident execute");
    {
      QnnGroupPerformance* const group = performance_group(operation);
      group->calls = checked_add_u64(group->calls, UINT64_C(1),
                                     "resident QNN group calls");
      group->execute_ns = checked_add_u64(group->execute_ns, execute_ns,
                                          "resident QNN execute time");
      group->native_input_bytes = checked_add_u64(
          group->native_input_bytes,
          checked_mul_u64(spec.input_rows, spec.input_features * sizeof(uint16_t),
                          "resident QNN input bytes"),
          "resident QNN input bytes");
      group->native_output_bytes = checked_add_u64(
          group->native_output_bytes,
          checked_mul_u64(spec.input_rows, spec.output_features * sizeof(uint16_t),
                          "resident QNN output bytes"),
          "resident QNN output bytes");
    }
    ++execute_count_;
    ++resident_execute_count_;
    if (!performance_) {
      std::cout << "HTP_GRAPH step=" << step << " layer=" << layer
                << " op=" << operation << " graph=" << graph.name
                << " resident=1 pid=" << getpid() << '\n';
    }
  }

  std::vector<float> recover_resident_fp16(
      const TqDecoderResidentTensor& tensor) const {
    if (tensor.data == nullptr || tensor.data_type != TQ_DECODER_TENSOR_FLOAT16) {
      fail("resident FP16 recovery tensor is invalid");
    }
    const auto* source = reinterpret_cast<const uint16_t*>(tensor.data);
    std::vector<float> result(static_cast<size_t>(tensor.element_count));
    for (size_t index = 0; index < result.size(); ++index) {
      result[index] = half_to_float(source[index]);
      if (!std::isfinite(result[index])) {
        fail("resident FP16 graph produced a non-finite value");
      }
    }
    return result;
  }

  uint64_t resident_execute_count() const { return resident_execute_count_; }
  uint64_t resident_registration_count() const {
    return resident_registration_count_;
  }

  // The Phase-5 workspace is owned by the decoder adapter, while these
  // memhandles are owned by the main linear runtime.  They must be removed
  // before decoder shutdown frees rpcmem, including on exception paths.
  void release_resident_bindings() noexcept {
    if (qnn_ == nullptr) return;
    resident_bindings_.clear();
    for (auto& entry : resident_region_handles_) {
      deregister_resident_handle(&entry.second.handle);
    }
    resident_region_handles_.clear();
    resident_workspace_identity_ = 0;
  }

  size_t context_count() const { return contexts_.size(); }
  size_t graph_count() const { return graph_count_; }
  size_t execute_count() const { return execute_count_; }
  const A16Saturation& saturation_stats() const { return saturation_; }

  const QnnPerformance& performance_stats() const { return performance_stats_; }

 private:
  struct ResidentGraphBinding {
    size_t context = 0;
    Qnn_MemHandle_t input = nullptr;
    Qnn_MemHandle_t output = nullptr;
  };

  struct ResidentRegionBinding {
    Qnn_MemHandle_t handle = nullptr;
    Qnn_DataType_t data_type = QNN_DATATYPE_UNDEFINED;
    std::vector<uint32_t> dimensions;
  };

  Qnn_MemHandle_t resident_region_handle(
      size_t context_index, int fd, uint64_t allocation_bytes,
      uint64_t offset, const TensorMetadata& metadata,
      const std::string& what) {
    const std::pair<size_t, uint64_t> key{context_index, offset};
    const auto found = resident_region_handles_.find(key);
    if (found != resident_region_handles_.end()) {
      if (found->second.handle == nullptr ||
          found->second.data_type != metadata.data_type ||
          found->second.dimensions != metadata.dimensions) {
        fail("Phase-5 resident region is reused with incompatible tensor metadata: " +
             what);
      }
      return found->second.handle;
    }
    Qnn_MemHandle_t handle = register_resident_region(
        contexts_[context_index].handle, fd, allocation_bytes, offset,
        metadata, what);
    resident_region_handles_.emplace(
        key, ResidentRegionBinding{handle, metadata.data_type,
                                   metadata.dimensions});
    resident_registration_count_ = checked_add_u64(
        resident_registration_count_, UINT64_C(1),
        "Phase-5 resident mem registrations");
    return handle;
  }

  Qnn_MemHandle_t register_resident_region(
      Qnn_ContextHandle_t context, int fd, uint64_t allocation_bytes,
      uint64_t offset, const TensorMetadata& metadata,
      const std::string& what) {
    QnnMemHtp_Descriptor_t htp{};
    htp.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp.size = allocation_bytes;
    htp.sharedBufferConfig.fd = fd;
    htp.sharedBufferConfig.offset = offset;
    Qnn_MemDescriptor_t descriptor{};
    descriptor.memShape.numDim =
        static_cast<uint32_t>(metadata.dimensions.size());
    descriptor.memShape.dimSize =
        const_cast<uint32_t*>(metadata.dimensions.data());
    descriptor.memShape.shapeConfig = nullptr;
    descriptor.dataType = metadata.data_type;
    descriptor.memType = QNN_MEM_TYPE_CUSTOM;
    descriptor.customInfo = &htp;
    Qnn_MemHandle_t handle = nullptr;
    const Qnn_ErrorHandle_t status =
        qnn_->QNN_INTERFACE_VER_NAME.memRegister(
            context, &descriptor, 1, &handle);
    if (status != QNN_SUCCESS || handle == nullptr) {
      fail("QnnMem_register failed for " + what + ": " + qnn_error(status));
    }
    return handle;
  }

  void deregister_resident_handle(Qnn_MemHandle_t* handle) noexcept {
    if (handle == nullptr || *handle == nullptr || qnn_ == nullptr ||
        qnn_->QNN_INTERFACE_VER_NAME.memDeRegister == nullptr) {
      return;
    }
    (void)qnn_->QNN_INTERFACE_VER_NAME.memDeRegister(handle, 1);
    *handle = nullptr;
  }

  QnnGroupPerformance* performance_group(const std::string& operation) {
    if (operation == "q_proj" || operation == "k_proj" || operation == "v_proj" ||
        operation == "o_proj") {
      return &performance_stats_.projection;
    }
    if (operation == "gate_proj" || operation == "up_proj" ||
        operation == "down_proj") {
      return &performance_stats_.mlp;
    }
    if (operation == "lm_head") return &performance_stats_.lm_head;
    fail("unclassified QNN operation for Phase-7 accounting: " + operation);
  }

  static std::string dl_error() {
    const char* message = dlerror();
    return message == nullptr ? "unknown dlopen error" : message;
  }

  void load_interfaces() {
    dlerror();
    auto get_providers = reinterpret_cast<GetQnnProviders>(
        dlsym(backend_library_, "QnnInterface_getProviders"));
    if (get_providers == nullptr) fail("QnnInterface_getProviders is unavailable: " + dl_error());
    const QnnInterface_t** providers = nullptr;
    uint32_t provider_count = 0;
    if (get_providers(&providers, &provider_count) != QNN_SUCCESS || providers == nullptr) {
      fail("failed to enumerate QNN interface providers");
    }
    for (uint32_t index = 0; index < provider_count; ++index) {
      const QnnInterface_t* provider = providers[index];
      if (provider != nullptr &&
          provider->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
          provider->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) {
        qnn_ = provider;
        break;
      }
    }
    if (qnn_ == nullptr) fail("no compatible QNN core interface provider");
    const auto& qnn_api = qnn_->QNN_INTERFACE_VER_NAME;
    if (qnn_api.backendCreate == nullptr || qnn_api.backendFree == nullptr ||
        qnn_api.deviceCreate == nullptr || qnn_api.deviceFree == nullptr ||
        qnn_api.contextCreateFromBinary == nullptr || qnn_api.contextFree == nullptr ||
        qnn_api.graphRetrieve == nullptr || qnn_api.graphExecute == nullptr) {
      fail("QNN core provider lacks a required backend/device/context/graph API");
    }
    if (qnn_api.memRegister == nullptr || qnn_api.memDeRegister == nullptr) {
      fail("QNN core provider lacks resident-memory registration APIs");
    }

    dlerror();
    auto get_system_providers = reinterpret_cast<GetQnnSystemProviders>(
        dlsym(system_library_, "QnnSystemInterface_getProviders"));
    if (get_system_providers == nullptr) {
      fail("QnnSystemInterface_getProviders is unavailable: " + dl_error());
    }
    const QnnSystemInterface_t** system_providers = nullptr;
    uint32_t system_provider_count = 0;
    if (get_system_providers(&system_providers, &system_provider_count) != QNN_SUCCESS ||
        system_providers == nullptr) {
      fail("failed to enumerate QNN system interface providers");
    }
    for (uint32_t index = 0; index < system_provider_count; ++index) {
      const QnnSystemInterface_t* provider = system_providers[index];
      if (provider != nullptr && provider->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR &&
          provider->systemApiVersion.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
        system_ = provider;
        break;
      }
    }
    if (system_ == nullptr) fail("no compatible QNN system interface provider");
    const auto& system_api = system_->QNN_SYSTEM_INTERFACE_VER_NAME;
    if (system_api.systemContextCreate == nullptr || system_api.systemContextFree == nullptr) {
      fail("QNN system provider lacks context create/free APIs");
    }
    if (system_api.systemContextGetMetaData == nullptr &&
        system_api.systemContextGetBinaryInfo == nullptr) {
      fail("QNN system provider lacks a context metadata API");
    }
  }

  void require_context_switching_capabilities() const {
    if (qnn_->QNN_INTERFACE_VER_NAME.propertyHasCapability == nullptr) {
      fail("QNN backend does not expose propertyHasCapability");
    }
    const Qnn_ErrorHandle_t memory_limit =
        qnn_->QNN_INTERFACE_VER_NAME.propertyHasCapability(
            QNN_PROPERTY_CONTEXT_SUPPORT_CONFIG_MEMORY_LIMIT_HINT);
    if (memory_limit != QNN_PROPERTY_SUPPORTED) {
      fail("QNN backend does not support the required context memory-limit hint: " +
           qnn_error(memory_limit));
    }
    const Qnn_ErrorHandle_t persistent =
        qnn_->QNN_INTERFACE_VER_NAME.propertyHasCapability(
            QNN_PROPERTY_CONTEXT_SUPPORT_CONFIG_PERSISTENT_BINARY);
    if (persistent != QNN_PROPERTY_SUPPORTED) {
      fail("QNN backend does not support the required persistent context binary: " +
           qnn_error(persistent));
    }
    std::cout << "QNN_CONTEXT_SWITCHING_READY persistent_binary=1 memory_limit_hint_mb="
              << kContextMemoryLimitMb << " pid=" << getpid() << '\n';
  }

  void inspect_context(LoadedContext* context) const {
    QnnSystemContext_Handle_t system_context = nullptr;
    const Qnn_ErrorHandle_t create_error =
        system_->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextCreate(&system_context);
    if (create_error != QNN_SUCCESS) {
      fail("systemContextCreate failed: " + qnn_error(create_error));
    }
    try {
      const QnnSystemContext_BinaryInfo_t* binary_info = nullptr;
      Qnn_ContextBinarySize_t binary_info_size = 0;
      Qnn_ErrorHandle_t info_error = QNN_SUCCESS;
      if (system_->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextGetMetaData != nullptr) {
        info_error = system_->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextGetMetaData(
            system_context, context->resident.data(), context->resident.size(),
            &binary_info);
      } else {
        info_error = system_->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextGetBinaryInfo(
            system_context, context->resident.data(), context->resident.size(),
            &binary_info, &binary_info_size);
      }
      // Some Android QNN System implementations leave the deprecated
      // binaryInfoSize output at zero on success. The metadata pointer is the
      // documented object required by the caller and is owned by the system
      // context until systemContextFree().
      if (info_error != QNN_SUCCESS || binary_info == nullptr) {
        fail("QNN context metadata lookup failed: " + qnn_error(info_error));
      }
      uint32_t graph_count = 0;
      const QnnSystemContext_GraphInfo_t* graphs = binary_graphs(*binary_info, &graph_count);
      if (graphs == nullptr || graph_count == 0) fail("context binary contains no graphs");
      context->graphs.reserve(graph_count);
      for (uint32_t index = 0; index < graph_count; ++index) {
        uint32_t input_count = 0;
        uint32_t output_count = 0;
        Qnn_Tensor_t* inputs = nullptr;
        Qnn_Tensor_t* outputs = nullptr;
        const char* name = graph_info(graphs[index], &input_count, &inputs, &output_count, &outputs);
        if (name == nullptr || input_count != 1 || output_count != 1 ||
            inputs == nullptr || outputs == nullptr) {
          fail("every Phase-2 HTP graph must have exactly one input and one output");
        }
        GraphMetadata graph;
        graph.name = name;
        graph.input = copy_tensor_metadata(inputs[0]);
        graph.output = copy_tensor_metadata(outputs[0]);
        if (!context->graph_by_name.emplace(graph.name, context->graphs.size()).second) {
          fail("duplicate graph name inside a context: " + graph.name);
        }
        context->graphs.push_back(std::move(graph));
      }
    } catch (...) {
      system_->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextFree(system_context);
      throw;
    }
    const Qnn_ErrorHandle_t free_error =
        system_->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextFree(system_context);
    if (free_error != QNN_SUCCESS) fail("systemContextFree failed: " + qnn_error(free_error));
  }

  const GraphMetadata& find_graph(const GraphSpec& spec) const {
    if (spec.context >= contexts_.size()) fail(spec.prefix + " context index is out of range");
    const LoadedContext& context = contexts_[spec.context];
    const auto found = context.graph_by_name.find(spec.name);
    if (found == context.graph_by_name.end()) {
      fail(spec.prefix + " graph is absent from its context: " + spec.name);
    }
    return context.graphs[found->second];
  }

  static bool close_scale(float left, float right) {
    return std::abs(left - right) <= std::max(1.0e-10f, std::abs(right) * 1.0e-5f);
  }

  static void validate_graph(const GraphSpec& spec, const GraphMetadata& graph) {
    if (graph.input.data_format != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER ||
        graph.output.data_format != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER ||
        graph.input.data_type != static_cast<Qnn_DataType_t>(spec.input_dtype) ||
        graph.output.data_type != static_cast<Qnn_DataType_t>(spec.output_dtype)) {
      fail(spec.prefix + " is not a dense graph with the planned native dtype");
    }
    const std::vector<uint32_t> expected_input = {
        static_cast<uint32_t>(spec.input_rows), static_cast<uint32_t>(spec.input_features)};
    const std::vector<uint32_t> expected_output = {
        static_cast<uint32_t>(spec.input_rows), static_cast<uint32_t>(spec.output_features)};
    if (graph.input.dimensions != expected_input || graph.output.dimensions != expected_output) {
      fail(spec.prefix + " graph dimensions do not match full_model.plan");
    }
    if (!spec.input_name.empty() && graph.input.name != spec.input_name) {
      fail(spec.prefix + " input tensor name mismatch");
    }
    if (!spec.output_name.empty() && graph.output.name != spec.output_name) {
      fail(spec.prefix + " output tensor name mismatch");
    }
    if (spec.numeric_format == "fixed_point" &&
        (!close_scale(graph.input.scale, spec.input_scale) ||
         !close_scale(graph.output.scale, spec.output_scale) ||
         graph.input.offset != spec.input_offset ||
         graph.output.offset != spec.output_offset)) {
      fail(spec.prefix + " scale/offset metadata does not match its context binary");
    }
  }

  void cleanup() noexcept {
    if (qnn_ != nullptr) {
      release_resident_bindings();
      for (auto context = contexts_.rbegin(); context != contexts_.rend(); ++context) {
        if (context->handle != nullptr) {
          qnn_->QNN_INTERFACE_VER_NAME.contextFree(context->handle, nullptr);
          context->handle = nullptr;
        }
      }
      if (device_ != nullptr) {
        qnn_->QNN_INTERFACE_VER_NAME.deviceFree(device_);
        device_ = nullptr;
      }
      if (backend_ != nullptr) {
        qnn_->QNN_INTERFACE_VER_NAME.backendFree(backend_);
        backend_ = nullptr;
      }
    }
    // Keep QAIRT DSOs mapped until Android tears down the process.  The HTP
    // backend registers process-exit work on current S26 firmware; explicitly
    // unloading it after backendFree leaves that callback pointing at an
    // unmapped DSO and turns an otherwise successful run into SIGSEGV.
  }

  void* backend_library_ = nullptr;
  void* system_library_ = nullptr;
  const QnnInterface_t* qnn_ = nullptr;
  const QnnSystemInterface_t* system_ = nullptr;
  Qnn_BackendHandle_t backend_ = nullptr;
  Qnn_DeviceHandle_t device_ = nullptr;
  std::vector<LoadedContext> contexts_;
  mutable size_t graph_count_ = 0;
  size_t execute_count_ = 0;
  bool performance_ = false;
  A16Saturation saturation_;
  QnnPerformance performance_stats_;
  std::unordered_map<std::string, ResidentGraphBinding> resident_bindings_;
  std::map<std::pair<size_t, uint64_t>, ResidentRegionBinding>
      resident_region_handles_;
  uint64_t resident_workspace_identity_ = 0;
  uint64_t resident_execute_count_ = 0;
  uint64_t resident_registration_count_ = 0;
};

struct ResidentLinearBindingGuard {
  QnnRuntime* runtime = nullptr;
  bool active = false;
  ~ResidentLinearBindingGuard() {
    if (active && runtime != nullptr) runtime->release_resident_bindings();
  }
};

struct RunnerOptions {
  bool decode_benchmark = false;
  bool benchmark_logits = false;
  bool benchmark_ignore_eos = false;
  size_t warmup_runs = 1;
  size_t warmup_generated_tokens = 3;
  size_t measurement_runs = 1;
  std::string kv_mode = "tq4-lm-wht";
  std::string token_mode = "teacher";
  bool decode_steps_overridden = false;
  size_t decode_steps = 0;
  bool chunk_size_overridden = false;
  size_t chunk_size = 0;
  // Explicit bounded diagnostic for a chunk_ppl_128 artifact.  This is not a
  // shortened PPL run: only --chunk-limit 1 is accepted, row 127 is left
  // unscored, and the runner emits a separate CHUNK_CANARY protocol.
  bool chunk_limit_overridden = false;
  size_t chunk_limit = 0;
  std::string input_ids;
  std::string output_dir = "outputs";
  std::string cache_path;
  bool dump_intermediates = false;
  bool performance = false;
  // Phase-3D: which backend executes TQ_KV_APPEND.
  std::string kv_append_backend = "cpu";
  std::string kv_append_adapter_dir;
  // Phase-4: which backend executes fused direct-packed attention.  CPU is
  // the compatibility/reference default.  HTP preserves the same invocation
  // and application-owned KV allocation and fails closed (no CPU fallback).
  std::string attention_backend = "cpu";
  std::string attention_adapter_dir;
  // Phase-5: keep the repeated decoder hidden/intermediate tensors in one
  // rpcmem workspace and run RMSNorm, RoPE, residuals and gated activation on
  // HTP.  CPU remains the backward-compatible default.
  std::string decoder_backend = "cpu";
  std::string decoder_adapter_dir;
  // Keep --attention-backend cpu backward compatible with the original
  // two-pass implementation, while allowing a full-model CPU online-softmax
  // control that follows the same packed/tiled recurrence as the HTP kernel.
  std::string cpu_attention_algorithm = "two-pass";
  // The HTP same-invocation oracle is independently selectable.  Explicit
  // sequence boundaries make long-context coverage possible without paying
  // for a CPU shadow on every HTP invocation.
  std::string attention_shadow_reference = "two-pass";
  std::vector<uint32_t> attention_shadow_sequences;
  // Negative-control override: "file" forces a file-backed store even under
  // either HTP backend, which the corresponding adapter must reject.
  std::string kv_store = "auto";
  // Phase-4 attention graphs can bind a compact plane sized to the executed
  // schedule.  "plan" preserves historical Phase-2/3 TQ4 allocation sizes;
  // "active" uses only tokens that this run can address.
  std::string kv_capacity = "plan";
  // Orthogonal graph-dispatch ablation.  The historical implementation is
  // head-wise encode-and-append plus layer-wise all-head attention.
  // AUTO selects the validated layer/layer plan whenever both KV operations
  // run on HTP, while retaining the compatible path for CPU-backed runs.
  std::string decoder_execution_plan = "auto";
};

size_t parse_size_option(const std::string& text, const std::string& name) {
  if (text.empty() || text.front() == '-') fail("--" + name + " must be non-negative");
  size_t consumed = 0;
  const unsigned long long value = std::stoull(text, &consumed);
  if (consumed != text.size() || value > std::numeric_limits<size_t>::max()) {
    fail("invalid --" + name + " value: " + text);
  }
  return static_cast<size_t>(value);
}

std::vector<uint32_t> parse_u32_csv(const std::string& text,
                                    const std::string& name) {
  if (text.empty()) fail("--" + name + " must not be empty");
  std::vector<uint32_t> result;
  size_t begin = 0;
  while (begin < text.size()) {
    const size_t comma = text.find(',', begin);
    const std::string item = text.substr(
        begin, comma == std::string::npos ? std::string::npos : comma - begin);
    const size_t value = parse_size_option(item, name);
    if (value == 0 || value > std::numeric_limits<uint32_t>::max()) {
      fail("--" + name + " entries must be positive uint32 values");
    }
    result.push_back(static_cast<uint32_t>(value));
    if (comma == std::string::npos) break;
    begin = comma + 1;
    if (begin == text.size()) fail("--" + name + " must not end with a comma");
  }
  if (!std::is_sorted(result.begin(), result.end())) {
    fail("--" + name + " entries must be sorted");
  }
  if (std::adjacent_find(result.begin(), result.end()) != result.end()) {
    fail("--" + name + " entries must be unique");
  }
  return result;
}

std::string format_u32_csv(const std::vector<uint32_t>& values) {
  if (values.empty()) return "none";
  std::ostringstream text;
  for (size_t index = 0; index < values.size(); ++index) {
    if (index != 0) text << ',';
    text << values[index];
  }
  return text.str();
}

RunnerOptions read_runner_options(const CliArgs& args) {
  RunnerOptions result;
  tqmem::batched = false;
  tqmem::slot_registration_rolling = false;
  if (args.count("current-slot-registration")) {
    const auto& mode = args.at("current-slot-registration");
    if (mode != "eager" && mode != "rolling")
      fail("--current-slot-registration must be eager or rolling");
    tqmem::slot_registration_rolling = mode == "rolling";
  }
  if (args.count("mem-registration")) {
    const auto& mode = args.at("mem-registration");
    if (mode != "individual" && mode != "batched") fail("--mem-registration must be individual or batched");
    tqmem::batched = mode == "batched";
  }
  tqresidency::policy = {};
  if (args.count("graph-residency")) {
    const auto& value = args.at("graph-residency");
    if (value != "switching" && value != "retained")
      fail("--graph-residency must be switching or retained");
    tqresidency::policy.enabled = value == "retained";
  }
  for (const char* key : {"graph-retain-count", "graph-retain-contexts", "graph-retain-phase"})
    if (args.count(key) && !tqresidency::policy.enabled)
      fail(std::string("--") + key + " requires --graph-residency retained");
  auto bounded_retention = [&](const char* key, uint32_t* target) {
    if (!args.count(key)) return;
    const size_t value = parse_size_option(args.at(key), key);
    if (value == 0 || value > 256) fail(std::string("--") + key + " must be 1..256");
    *target = static_cast<uint32_t>(value);
  };
  bounded_retention("graph-retain-count", &tqresidency::policy.graphs_per_context);
  bounded_retention("graph-retain-contexts", &tqresidency::policy.context_limit);
  if (args.count("graph-retain-phase")) {
    const auto& value = args.at("graph-retain-phase");
    if (value != "decode" && value != "all") fail("--graph-retain-phase must be decode or all");
    tqresidency::policy.decode_only = value == "decode";
  }
  auto boolean = [&](const char* name, bool* target) {
    if (args.count(name) == 0) return;
    if (args.at(name) != "0" && args.at(name) != "1")
      fail(std::string("--") + name + " must be 0 or 1");
    *target = args.at(name) == "1";
  };
  boolean("decode-benchmark", &result.decode_benchmark);
  boolean("benchmark-logits", &result.benchmark_logits);
  boolean("benchmark-ignore-eos", &result.benchmark_ignore_eos);
  if (args.count("warmup-runs")) result.warmup_runs = parse_size_option(args.at("warmup-runs"), "warmup-runs");
  if (args.count("warmup-generated-tokens")) result.warmup_generated_tokens = parse_size_option(args.at("warmup-generated-tokens"), "warmup-generated-tokens");
  if (args.count("measurement-runs")) result.measurement_runs = parse_size_option(args.at("measurement-runs"), "measurement-runs");
  if (result.warmup_runs > 10 || result.measurement_runs == 0 || result.measurement_runs > 10)
    fail("benchmark repetition count out of bounds");
  if (!result.decode_benchmark && (args.count("warmup-runs") || args.count("warmup-generated-tokens") ||
      args.count("measurement-runs") || args.count("benchmark-logits") || args.count("benchmark-ignore-eos")))
    fail("autoregressive options require --decode-benchmark 1");
  if (args.count("kv-mode") != 0) result.kv_mode = args.at("kv-mode");
  if (args.count("token-mode") != 0) result.token_mode = args.at("token-mode");
  if (args.count("decode-steps") != 0) {
    result.decode_steps_overridden = true;
    result.decode_steps = parse_size_option(args.at("decode-steps"), "decode-steps");
  }
  if (args.count("chunk-size") != 0) {
    result.chunk_size_overridden = true;
    result.chunk_size = parse_size_option(args.at("chunk-size"), "chunk-size");
  }
  if (args.count("chunk-limit") != 0) {
    result.chunk_limit_overridden = true;
    result.chunk_limit = parse_size_option(args.at("chunk-limit"), "chunk-limit");
  }
  if (args.count("input-ids") != 0) result.input_ids = args.at("input-ids");
  if (args.count("output-dir") != 0) result.output_dir = args.at("output-dir");
  if (args.count("cache-path") != 0) result.cache_path = args.at("cache-path");
  if (args.count("dump-intermediates") != 0) {
    const std::string& value = args.at("dump-intermediates");
    if (value != "0" && value != "1") fail("--dump-intermediates must be 0 or 1");
    result.dump_intermediates = value == "1";
  }
  if (args.count("performance") != 0) {
    const std::string& value = args.at("performance");
    if (value != "0" && value != "1") fail("--performance must be 0 or 1");
    result.performance = value == "1";
  }
  if (args.count("kv-append-backend") != 0) {
    result.kv_append_backend = args.at("kv-append-backend");
  }
  if (args.count("kv-append-adapter-dir") != 0) {
    result.kv_append_adapter_dir = args.at("kv-append-adapter-dir");
  }
  if (args.count("attention-backend") != 0) {
    result.attention_backend = args.at("attention-backend");
  }
  if (args.count("attention-adapter-dir") != 0) {
    result.attention_adapter_dir = args.at("attention-adapter-dir");
  }
  if (args.count("decoder-backend") != 0) {
    result.decoder_backend = args.at("decoder-backend");
  }
  if (args.count("decoder-adapter-dir") != 0) {
    result.decoder_adapter_dir = args.at("decoder-adapter-dir");
  }
  if (args.count("cpu-attention-algorithm") != 0) {
    result.cpu_attention_algorithm = args.at("cpu-attention-algorithm");
  }
  if (args.count("attention-shadow-reference") != 0) {
    result.attention_shadow_reference = args.at("attention-shadow-reference");
  }
  if (args.count("attention-shadow-sequences") != 0) {
    result.attention_shadow_sequences = parse_u32_csv(
        args.at("attention-shadow-sequences"), "attention-shadow-sequences");
  }
  if (args.count("kv-store") != 0) result.kv_store = args.at("kv-store");
  if (args.count("kv-capacity") != 0)
    result.kv_capacity = args.at("kv-capacity");
  if (args.count("decoder-execution-plan") != 0)
    result.decoder_execution_plan = args.at("decoder-execution-plan");
  if (result.kv_mode != "fp16" && result.kv_mode != "tq4-lm-wht") {
    fail("--kv-mode must be fp16 or tq4-lm-wht");
  }
  if (result.kv_append_backend != "cpu" && result.kv_append_backend != "htp") {
    fail("--kv-append-backend must be cpu or htp");
  }
  if (result.attention_backend != "cpu" && result.attention_backend != "htp") {
    fail("--attention-backend must be cpu or htp");
  }
  if (result.decoder_backend != "cpu" && result.decoder_backend != "htp") {
    fail("--decoder-backend must be cpu or htp");
  }
  if (result.cpu_attention_algorithm != "two-pass" &&
      result.cpu_attention_algorithm != "packed-online") {
    fail("--cpu-attention-algorithm must be two-pass or packed-online");
  }
  if (result.attention_shadow_reference != "two-pass" &&
      result.attention_shadow_reference != "packed-online") {
    fail("--attention-shadow-reference must be two-pass or packed-online");
  }
  if (result.kv_store != "auto" && result.kv_store != "file" &&
      result.kv_store != "rpcmem") {
    fail("--kv-store must be auto, file or rpcmem");
  }
  if (result.kv_capacity != "plan" && result.kv_capacity != "active") {
    fail("--kv-capacity must be plan or active");
  }
  if (result.decoder_execution_plan == "auto") {
    result.decoder_execution_plan =
        result.kv_append_backend == "htp" &&
                result.attention_backend == "htp"
            ? "layer-layer"
            : "head-layer";
  }
  if (result.decoder_execution_plan == "encode-attention")
    result.decoder_execution_plan = "layer-fused";
  if (result.decoder_execution_plan == "decoder-layer-split")
    result.decoder_execution_plan = "decoder-layer-separate-encode-attention";
  if (result.decoder_execution_plan == "decoder-layer" ||
      result.decoder_execution_plan == "decoder-layer-fused")
    result.decoder_execution_plan = "decoder-layer-fused-encode-attention";
  if (result.decoder_execution_plan != "head-head" &&
      result.decoder_execution_plan != "head-layer" &&
      result.decoder_execution_plan != "layer-head" &&
      result.decoder_execution_plan != "layer-layer" &&
      result.decoder_execution_plan != "layer-fused" &&
      result.decoder_execution_plan != "decoder-layer-separate-encode-attention" &&
      result.decoder_execution_plan != "decoder-layer-fused-encode-attention") {
    fail("--decoder-execution-plan must be auto, head-head, head-layer, "
         "layer-head, layer-layer, decoder-layer-separate-encode-attention, "
         "decoder-layer-fused-encode-attention, "
         "layer-fused (legacy aliases: decoder-layer-split, decoder-layer-fused, "
         "decoder-layer, encode-attention)");
  }
  if ((result.decoder_execution_plan == "decoder-layer-separate-encode-attention" ||
       result.decoder_execution_plan == "decoder-layer-fused-encode-attention") &&
      (result.decoder_backend != "htp" || result.kv_mode != "tq4-lm-wht")) {
    fail("decoder-layer requires HTP decoder and tq4-lm-wht");
  }
  if (result.decoder_execution_plan == "layer-fused" &&
      result.kv_mode != "tq4-lm-wht") {
    fail("--decoder-execution-plan layer-fused currently requires "
         "--kv-mode tq4-lm-wht");
  }
  if (result.decoder_execution_plan != "head-layer" &&
      (result.kv_append_backend != "htp" ||
       result.attention_backend != "htp")) {
    fail("non-default --decoder-execution-plan requires HTP append and HTP "
         "attention");
  }
  if (result.kv_append_backend == "htp" && result.kv_append_adapter_dir.empty()) {
    fail("--kv-append-backend htp requires --kv-append-adapter-dir");
  }
  if (result.kv_append_backend == "cpu" && !result.kv_append_adapter_dir.empty()) {
    fail("--kv-append-adapter-dir requires --kv-append-backend htp");
  }
  if (result.attention_backend == "htp" &&
      result.attention_adapter_dir.empty()) {
    fail("--attention-backend htp requires --attention-adapter-dir");
  }
  if (result.attention_backend == "cpu" &&
      !result.attention_adapter_dir.empty()) {
    fail("--attention-adapter-dir requires --attention-backend htp");
  }
  if (result.decoder_backend == "htp" &&
      result.decoder_adapter_dir.empty()) {
    fail("--decoder-backend htp requires --decoder-adapter-dir");
  }
  if (result.decoder_backend == "cpu" &&
      !result.decoder_adapter_dir.empty()) {
    fail("--decoder-adapter-dir requires --decoder-backend htp");
  }
  if (result.decoder_backend == "htp" &&
      (result.kv_append_backend != "htp" ||
       result.attention_backend != "htp" || result.kv_store != "rpcmem")) {
    fail("--decoder-backend htp requires HTP append, HTP attention and "
         "--kv-store rpcmem");
  }
  if (tqmem::slot_registration_rolling &&
      (!result.decode_benchmark || result.decoder_backend != "htp" ||
       (result.decoder_execution_plan != "decoder-layer-separate-encode-attention" &&
        result.decoder_execution_plan != "decoder-layer-fused-encode-attention")))
    fail("rolling current-slot registration requires integrated HTP M=1 decode benchmark");
  if (result.attention_backend != "htp" &&
      !result.attention_shadow_sequences.empty()) {
    fail("--attention-shadow-sequences requires --attention-backend htp");
  }
#ifndef TQ_WITH_HTP_APPEND
  if (result.kv_append_backend == "htp") {
    fail("this build does not include the HTP KV append backend "
         "(compile with -DTQ_WITH_HTP_APPEND and device/tq_kv_append_htp.cpp)");
  }
#endif
#ifndef TQ_WITH_HTP_DECODER
  if (result.decoder_backend == "htp") {
    fail("this build does not include the HTP resident decoder backend "
         "(compile with -DTQ_WITH_HTP_DECODER and "
         "device/tq_decoder_resident_htp.cpp)");
  }
#endif
#ifndef TQ_WITH_HTP_ATTENTION
  if (result.attention_backend == "htp") {
    fail("this build does not include the HTP attention backend "
         "(compile with -DTQ_WITH_HTP_ATTENTION and "
         "device/tq_decode_attention_htp.cpp)");
  }
#endif
  if (result.token_mode != "teacher" && result.token_mode != "greedy") {
    fail("--token-mode must be teacher or greedy");
  }
  if (result.performance && result.dump_intermediates) {
    fail("--performance 1 requires --dump-intermediates 0");
  }
  if (result.performance && !result.attention_shadow_sequences.empty()) {
    fail("--performance 1 is incompatible with --attention-shadow-sequences");
  }
  if (result.performance && result.decoder_backend == "htp") {
    fail("Phase-5 resident decoder performance receipts are not yet enabled; "
         "run correctness mode first");
  }
  return result;
}

struct ModelConfig {
  size_t hidden_size = 0;
  size_t intermediate_size = 0;
  size_t layers = 0;
  size_t query_heads = 0;
  size_t kv_heads = 0;
  size_t head_dim = 0;
  size_t vocab_size = 0;
  size_t prefill_tokens = 0;
  size_t decode_steps = 0;
  size_t chunk_size = 0;
  size_t input_tokens = 0;
  size_t target_tokens = 0;
  size_t max_cache_tokens = 0;
  float rms_epsilon = 0.0f;
  float rope_theta = 0.0f;
  std::string cache_abi_id;
  std::string execution_profile = "phase2_default";
  std::string activation_transport_abi;
};

size_t model_context_count(const ModelConfig& config) {
  return expected_context_count(config.layers) *
      (config.execution_profile == "autoregressive_decode" ? 2 : 1);
}

ModelConfig read_model_config(const Plan& plan) {
  if (plan.get("schema") != "1") fail("full_model.plan schema must be 1");
  if (plan.get("kv_attention.abi") != kExpectedKvAttentionAbi) {
    fail("full_model.plan KV attention ABI must be " +
         std::string(kExpectedKvAttentionAbi));
  }
  const std::string activation_transport = plan.get("activation_transport.abi");
  if (activation_transport == kExpectedActivationTransportAbi) {
    if (plan.get("activation_transport.method") != "per_row_absmax" ||
        plan.float_value("activation_transport.normalized_absmax") !=
            kExpectedActivationNormalizedAbsmax ||
        plan.float_value("activation_transport.calibration_range_guard") !=
            kExpectedActivationRangeGuard) {
      fail("full_model.plan A16 activation transport contract differs");
    }
  } else if (activation_transport == kExpectedFp16ActivationTransportAbi) {
    if (plan.get("activation_transport.method") != "direct_ieee_fp16" ||
        plan.get("activation_transport.dtype") != "QNN_DATATYPE_FLOAT_16" ||
        plan.get("activation_transport.rounding") != "IEEE_RNE") {
      fail("full_model.plan FP16 activation transport contract differs");
    }
  } else {
    fail("full_model.plan activation transport ABI is unsupported");
  }
  ModelConfig result;
  result.activation_transport_abi = activation_transport;
  result.hidden_size = plan.size_value("model.hidden_size");
  result.intermediate_size = plan.size_value("model.intermediate_size");
  result.layers = plan.size_value("model.num_layers");
  result.query_heads = plan.size_value("model.num_query_heads");
  result.kv_heads = plan.size_value("model.num_kv_heads");
  result.head_dim = plan.size_value("model.head_dim");
  result.vocab_size = plan.size_value("model.vocab_size");
  result.prefill_tokens = plan.size_value("model.prefill_tokens");
  result.decode_steps = plan.size_value("model.decode_steps");
  if (plan.has("execution.profile")) {
    result.execution_profile = plan.get("execution.profile");
  }
  if (result.execution_profile == kChunkPplExecutionProfile) {
    result.chunk_size = plan.size_value("execution.chunk_size");
    result.input_tokens = plan.size_value("input_ids.count");
    result.target_tokens = plan.size_value("execution.target_count");
  }
  result.max_cache_tokens = plan.size_value("cache.max_tokens");
  result.rms_epsilon = plan.float_value("model.rms_eps");
  result.rope_theta = plan.float_value("model.rope_theta");
  result.cache_abi_id = plan.get("cache.abi_id");
  const bool qwen3_1_7b_contract =
      result.layers == kExpectedLayers && result.hidden_size == kExpectedHiddenSize &&
      result.intermediate_size == kExpectedIntermediateSize &&
      result.query_heads == kExpectedQueryHeads;
  const bool qwen3_4b_contract =
      result.layers == kExpected4BLayers &&
      result.hidden_size == kExpected4BHiddenSize &&
      result.intermediate_size == kExpected4BIntermediateSize &&
      result.query_heads == kExpected4BQueryHeads;
  const bool common_contract =
      (qwen3_1_7b_contract || qwen3_4b_contract) &&
      result.kv_heads == kExpectedKvHeads && result.head_dim == kExpectedHeadDim &&
      result.vocab_size == kExpectedVocabSize && result.rms_epsilon > 0.0f &&
      result.rope_theta > 0.0f;
  const bool phase2_schedule =
      result.execution_profile == "phase2_default" &&
      result.prefill_tokens == kExpectedPrefillTokens &&
      result.decode_steps == kExpectedDecodeSteps &&
      result.max_cache_tokens >= result.prefill_tokens + result.decode_steps;
  const bool chunk_ppl_schedule =
      result.execution_profile == kChunkPplExecutionProfile &&
      result.prefill_tokens == kChunkPplTokens && result.decode_steps == 0 &&
      result.chunk_size == kChunkPplTokens &&
      result.input_tokens == kChunkPplInputTokens &&
      result.target_tokens == kChunkPplTargetTokens &&
      result.input_tokens == checked_mul(kChunkPplSteps, result.chunk_size,
                                         "chunk-PPL input schedule") &&
      result.target_tokens + 1 == result.input_tokens &&
      result.max_cache_tokens >= result.input_tokens;
  const bool autoregressive_schedule = result.execution_profile == "autoregressive_decode" &&
      result.activation_transport_abi == kExpectedFp16ActivationTransportAbi &&
      result.prefill_tokens > 1 && result.prefill_tokens <= 128 && result.decode_steps > 0 &&
      result.prefill_tokens < result.max_cache_tokens &&
      result.decode_steps <= result.max_cache_tokens - result.prefill_tokens;
  if (!common_contract || (!phase2_schedule && !chunk_ppl_schedule && !autoregressive_schedule)) {
    fail("full_model.plan does not describe a supported Qwen3 execution schedule");
  }
  parse_abi_id(result.cache_abi_id);
  return result;
}

LayerConstants read_layer_constants(const Plan& plan, size_t layer,
                                    const ModelConfig& config) {
  const std::string prefix = "layer." + three_digits(layer) + ".";
  LayerConstants result;
  result.input_norm = read_exact<float>(plan.file(prefix + "input_norm"), config.hidden_size);
  result.post_norm = read_exact<float>(plan.file(prefix + "post_norm"), config.hidden_size);
  result.q_norm = read_exact<float>(plan.file(prefix + "q_norm"), config.head_dim);
  result.k_norm = read_exact<float>(plan.file(prefix + "k_norm"), config.head_dim);
  result.key_rotation.signs_in =
      read_exact<float>(plan.file(prefix + "key_signs_in"), config.head_dim);
  result.key_rotation.signs_out =
      read_exact<float>(plan.file(prefix + "key_signs_out"), config.head_dim);
  result.value_rotation.signs_in =
      read_exact<float>(plan.file(prefix + "value_signs_in"), config.head_dim);
  result.value_rotation.signs_out =
      read_exact<float>(plan.file(prefix + "value_signs_out"), config.head_dim);
  result.codebook = read_exact<float>(plan.file(prefix + "codebook"), 16);
  if (!std::is_sorted(result.codebook.begin(), result.codebook.end())) {
    fail(prefix + "codebook must be sorted");
  }
  return result;
}

LayerGraphSpecs read_layer_graphs(const Plan& plan, const std::string& phase,
                                  size_t layer, const ModelConfig& config) {
  const std::string prefix = "graph." + phase + ".layer." + three_digits(layer) + ".";
  LayerGraphSpecs result{
      read_graph_spec(plan, prefix + "q_proj"),
      read_graph_spec(plan, prefix + "k_proj"),
      read_graph_spec(plan, prefix + "v_proj"),
      read_graph_spec(plan, prefix + "o_proj"),
      read_graph_spec(plan, prefix + "gate_proj"),
      read_graph_spec(plan, prefix + "up_proj"),
      read_graph_spec(plan, prefix + "down_proj")};
  const size_t rows = phase == "prefill" ? config.prefill_tokens : 1;
  const size_t q_width = config.query_heads * config.head_dim;
  const size_t kv_width = config.kv_heads * config.head_dim;
  const std::array<std::pair<const GraphSpec*, std::pair<size_t, size_t>>, 7> expected = {{
      {&result.q, {config.hidden_size, q_width}},
      {&result.k, {config.hidden_size, kv_width}},
      {&result.v, {config.hidden_size, kv_width}},
      {&result.o, {q_width, config.hidden_size}},
      {&result.gate, {config.hidden_size, config.intermediate_size}},
      {&result.up, {config.hidden_size, config.intermediate_size}},
      {&result.down, {config.intermediate_size, config.hidden_size}},
  }};
  for (const auto& item : expected) {
    const GraphSpec& graph = *item.first;
    if (graph.input_rows != rows || graph.input_features != item.second.first ||
        graph.output_features != item.second.second ||
        graph.context >= model_context_count(config)) {
      fail(graph.prefix + " has a model-inconsistent shape/context");
    }
  }
  return result;
}

uint64_t touch_layer(const LayerConstants& layer) {
  return touch_vector(layer.input_norm) + touch_vector(layer.post_norm) +
         touch_vector(layer.q_norm) + touch_vector(layer.k_norm) +
         touch_vector(layer.key_rotation.signs_in) + touch_vector(layer.key_rotation.signs_out) +
         touch_vector(layer.value_rotation.signs_in) +
         touch_vector(layer.value_rotation.signs_out) + touch_vector(layer.codebook);
}

size_t layer_bytes(const LayerConstants& layer) {
  return sizeof(float) *
         (layer.input_norm.size() + layer.post_norm.size() + layer.q_norm.size() +
          layer.k_norm.size() + layer.key_rotation.signs_in.size() +
          layer.key_rotation.signs_out.size() + layer.value_rotation.signs_in.size() +
          layer.value_rotation.signs_out.size() + layer.codebook.size());
}

class FullModelRunner {
 public:
  FullModelRunner(const std::string& plan_path, const std::string& backend_path,
                  const std::string& system_path, RunnerOptions options,
                  PerformanceTimePoint main_started)
      : main_started_(main_started), plan_(plan_path), config_(read_model_config(plan_)),
        backend_path_(backend_path), system_path_(system_path),
        options_(std::move(options)) {
    if (const char* value = std::getenv("TQ_BENCHMARK_REPLAYS"))
      benchmark_replays_ = parse_size_option(value, "TQ_BENCHMARK_REPLAYS");
    if (benchmark_replays_ > 100 || (benchmark_replays_ != 0 &&
        (!benchmark_metrics || !chunk_ppl_mode() || options_.decoder_backend != "htp" ||
         options_.dump_intermediates || !options_.attention_shadow_sequences.empty() ||
         options_.chunk_limit_overridden)))
      fail("benchmark replays require instrumented full chunk128 HTP execution without diagnostics");
    decode_steps_ = options_.decode_steps_overridden ? options_.decode_steps
                                                     : config_.decode_steps;
    decode_attention_kernel_ =
        options_.cpu_attention_algorithm == "packed-online"
            ? &tq_decode_attention_packed_online_cpu
            : &tq_decode_attention_cpu;
    if (options_.decoder_backend == "htp" &&
        config_.activation_transport_abi !=
            kExpectedFp16ActivationTransportAbi) {
      fail("Phase-5 HTP resident decoder requires FP16 linear transport; "
           "A16 remains available through --decoder-backend cpu");
    }
    if (chunk_ppl_mode()) {
      if (!options_.chunk_size_overridden ||
          options_.chunk_size != config_.chunk_size) {
        fail("chunk_ppl_128 plan requires explicit --chunk-size 128");
      }
      if (options_.decode_steps_overridden) {
        fail("--decode-steps is incompatible with --chunk-size 128");
      }
      if (options_.token_mode != "teacher") {
        fail("chunk_ppl_128 supports teacher token mode only");
      }
      if (options_.dump_intermediates && !options_.chunk_limit_overridden) {
        fail("chunk_ppl_128 intermediate dumps require --chunk-limit 1");
      }
      if (options_.performance) {
        fail("chunk_ppl_128 requires --performance 0 so logits are retained");
      }
      if (options_.chunk_limit_overridden && options_.chunk_limit != 1) {
        fail("chunk_ppl_128 bounded diagnostic accepts only --chunk-limit 1");
      }
    } else {
      if (decoder_layer_mode() && config_.execution_profile != "autoregressive_decode")
        fail("decoder-layer currently requires chunk_ppl_128");
      if (options_.chunk_size_overridden) {
        fail("--chunk-size requires a chunk_ppl_128 plan");
      }
      if (options_.chunk_limit_overridden) {
        fail("--chunk-limit requires a chunk_ppl_128 plan");
      }
      if (decode_steps_ > config_.max_cache_tokens - config_.prefill_tokens) {
        fail("runtime decode schedule exceeds KV cache capacity");
      }
      if (options_.performance && decode_steps_ == 0) {
        fail("--performance 1 requires at least one decode step");
      }
    }
    if (options_.decode_benchmark && (config_.execution_profile != "autoregressive_decode" ||
        options_.decoder_backend != "htp" || options_.attention_backend != "htp" ||
        options_.kv_append_backend != "htp" || options_.token_mode != "greedy" ||
        options_.performance || options_.dump_intermediates || decode_steps_ == 0 ||
        !options_.attention_shadow_sequences.empty()))
      fail("decode benchmark requires the autoregressive greedy all-HTP profile without shadow/dumps/performance mode");
    if (config_.execution_profile == "autoregressive_decode" && !options_.decode_benchmark)
      fail("autoregressive_decode requires --decode-benchmark 1");
    for (const uint32_t sequence : options_.attention_shadow_sequences) {
      bool scheduled = false;
      if (chunk_ppl_mode()) {
        const size_t chunks =
            options_.chunk_limit_overridden ? options_.chunk_limit
                                             : kChunkPplSteps;
        const size_t last = checked_mul(chunks, config_.chunk_size,
                                        "shadow sequence schedule");
        scheduled = sequence <= last && sequence % config_.chunk_size == 0;
      } else {
        scheduled = sequence >= config_.prefill_tokens &&
                    sequence <= config_.prefill_tokens + decode_steps_;
      }
      if (!scheduled) {
        fail("--attention-shadow-sequences requests a sequence length that "
             "the fixed execution schedule never emits: " +
             std::to_string(sequence));
      }
    }
    output_dir_relative_ = options_.output_dir;
    output_dir_path_ = relative_path(plan_.root(), output_dir_relative_, "output-dir");
    cache_path_relative_ = options_.cache_path.empty() ? plan_.get("cache.path")
                                                       : options_.cache_path;
    cache_path_ = relative_path(plan_.root(), cache_path_relative_, "cache-path");
    if (options_.input_ids.empty()) {
      input_ids_relative_ = plan_.get("input_ids.path");
      input_ids_path_ = safe_input_path(plan_.root(), input_ids_relative_,
                                        "input_ids.path");
    } else {
      input_ids_path_ = safe_input_path(plan_.root(), options_.input_ids, "input-ids");
      input_ids_relative_ = stage_relative_input(plan_.root(), input_ids_path_, "input-ids");
    }
    if (cache_path_ == input_ids_path_ || cache_path_ == output_dir_path_) {
      fail("cache-path must not alias the input file or output directory");
    }
    load_resident_assets();
    assets_resident_ = PerformanceClock::now();
  }

  void run() {
    ensure_directory_tree(plan_.root(), output_dir_relative_, "output-dir");
    const size_t cache_separator = cache_path_relative_.find_last_of('/');
    if (cache_separator != std::string::npos) {
      ensure_directory_tree(plan_.root(), cache_path_relative_.substr(0, cache_separator),
                            "cache-path parent");
    }
    std::cout << "FULL_MODEL_PID pid=" << getpid() << '\n';
    std::cout << "FULL_MODEL_MODE kv_mode=" << options_.kv_mode
              << " token_mode=" << options_.token_mode
              << " decode_steps=" << decode_steps_
              << " dump_intermediates=" << (options_.dump_intermediates ? 1 : 0)
              << " cpu_attention_algorithm="
              << options_.cpu_attention_algorithm
              << " attention_shadow_reference="
              << options_.attention_shadow_reference
              << " attention_shadow_sequences="
              << format_u32_csv(options_.attention_shadow_sequences)
              << " input_ids=" << input_ids_relative_
              << " output_dir=" << output_dir_relative_
              << " cache_path=" << cache_path_relative_ << " pid=" << getpid() << '\n';
    std::cout << "DECODER_BACKEND_MODE backend=" << options_.decoder_backend
              << " resident_workspace="
              << (options_.decoder_backend == "htp" ? 1 : 0)
              << " pid=" << getpid() << '\n';
    if (config_.activation_transport_abi == kExpectedFp16ActivationTransportAbi) {
      std::cout << "FP16_TRANSPORT_READY abi="
                << kExpectedFp16ActivationTransportAbi
                << " method=direct_ieee_fp16 rounding=IEEE_RNE calibration=none"
                << " pid=" << getpid() << '\n';
    } else {
      std::cout << "A16_TRANSPORT_READY abi=" << kExpectedActivationTransportAbi
                << " method=per_row_absmax normalized_absmax="
                << kExpectedActivationNormalizedAbsmax
                << " calibration_range_guard=" << kExpectedActivationRangeGuard
                << " pid=" << getpid() << '\n';
    }
    if (options_.performance) {
      std::cout << "PHASE7_MODE performance=1 clock=steady_clock unit=ns prefill_tokens="
                << config_.prefill_tokens << " decode_steps=" << decode_steps_
                << " kv_mode=" << options_.kv_mode
                << " token_mode=" << options_.token_mode << " pid=" << getpid() << '\n';
    }
    const PerformanceTimePoint resident_touch_started = PerformanceClock::now();
    uint64_t checksum = touch_vector(embedding_) + touch_vector(final_norm_) +
                        touch_vector(input_ids_);
    size_t static_bytes = embedding_.size() * sizeof(uint16_t) +
                          final_norm_.size() * sizeof(float) +
                          input_ids_.size() * sizeof(int32_t);
    for (const LayerConstants& layer : layer_constants_) {
      checksum += touch_layer(layer);
      static_bytes += layer_bytes(layer);
    }
    size_t context_bytes = 0;
    for (const ResidentContext& context : resident_contexts_) {
      // The stage SHA inventory already authenticates every byte. Touch only
      // the mapping edges here; faulting all multi-GiB context pages would
      // defeat HTP graph switching before QNN has a chance to manage them.
      checksum += context.marker();
      context_bytes += context.size();
    }
    const PerformanceTimePoint resident_touch_finished = PerformanceClock::now();
    log_memory("resident_vectors");
    std::cout << "FULL_MODEL_RESIDENT_READY static_bytes=" << static_bytes
              << " context_bytes=" << context_bytes << " checksum=" << checksum
              << " pid=" << getpid() << '\n';

    const PerformanceTimePoint qnn_init_started = PerformanceClock::now();
    QnnRuntime runtime(backend_path_, system_path_, options_.performance);
    const PerformanceTimePoint qnn_init_finished = PerformanceClock::now();
    const PerformanceTimePoint context_load_started = PerformanceClock::now();
    runtime.load_contexts(std::move(resident_contexts_));
    const PerformanceTimePoint context_load_finished = PerformanceClock::now();
    const PerformanceTimePoint inventory_started = PerformanceClock::now();
    const std::vector<const GraphSpec*> graph_specs = all_graph_specs();
    runtime.validate_graph_inventory(graph_specs);
    if (runtime.context_count() != (decoder_layer_mode() ? (chunk_ppl_mode() ? 1u : 2u) : model_context_count(config_)) ||
        runtime.graph_count() != graph_specs.size()) {
      fail("resident QNN context/graph count mismatch");
    }
    const PerformanceTimePoint inventory_finished = PerformanceClock::now();
    std::cout << "FULL_MODEL_CONTEXTS_READY count=" << runtime.context_count()
              << " graphs=" << runtime.graph_count() << " pid=" << getpid() << '\n';
    log_memory("qnn_contexts");
    if (options_.performance) {
      const uint64_t main_to_assets_resident_ns = elapsed_ns(
          main_started_, assets_resident_, "main to resident assets");
      const uint64_t resident_touch_ns = elapsed_ns(
          resident_touch_started, resident_touch_finished, "resident touch");
      const uint64_t qnn_init_ns = elapsed_ns(
          qnn_init_started, qnn_init_finished, "QNN initialization");
      const uint64_t context_load_ns = elapsed_ns(
          context_load_started, context_load_finished, "QNN context load");
      const uint64_t inventory_ns = elapsed_ns(
          inventory_started, inventory_finished, "QNN graph inventory");
      uint64_t model_load_total_ns = checked_add_u64(
          main_to_assets_resident_ns, resident_touch_ns, "Phase-7 model load total");
      model_load_total_ns = checked_add_u64(
          model_load_total_ns, qnn_init_ns, "Phase-7 model load total");
      model_load_total_ns = checked_add_u64(
          model_load_total_ns, context_load_ns, "Phase-7 model load total");
      model_load_total_ns = checked_add_u64(
          model_load_total_ns, inventory_ns, "Phase-7 model load total");
      std::cout << "PHASE7_MODEL_LOAD main_to_assets_resident_ns="
                << main_to_assets_resident_ns
                << " resident_touch_ns=" << resident_touch_ns
                << " qnn_init_ns=" << qnn_init_ns
                << " context_load_ns=" << context_load_ns
                << " inventory_ns=" << inventory_ns
                << " total_ns=" << model_load_total_ns << " pid=" << getpid() << '\n';
    }

    // The cache must outlive every adapter-owned QnnMem handle that refers to
    // it. Declare it before the RAII adapter guards so reverse destruction
    // shuts attention/append down before releasing rpcmem.
    std::unique_ptr<KvCacheStore> cache = make_cache();
    kv_durable_sync_ = cache->durable_sync();
    // Historical evidence spelling retained for receipt compatibility:
    // dispatch=one_layer_all_heads.  The runtime marker below generalizes it.
    const bool layer_append =
        options_.decoder_execution_plan.rfind("layer-", 0) == 0 || decoder_layer_mode();
    const bool fused_ea_attention =
        options_.decoder_execution_plan == "layer-fused" || decoder_layer_mode();
    const bool head_attention =
        options_.decoder_execution_plan.size() >= 5 &&
        options_.decoder_execution_plan.compare(
              options_.decoder_execution_plan.size() - 5, 5, "-head") == 0;
#if defined(TQ_WITH_HTP_APPEND) || defined(TQ_WITH_HTP_ATTENTION)
    // Register only positions that this run can issue. Preparing every possible
    // M=1 position in a large-capacity cache would waste millions of handles.
    std::vector<uint32_t> slot_rows;
    std::vector<uint32_t> slot_positions;
    auto prepare_slot = [&](size_t rows, size_t position) {
      if (rows == 0 || rows > std::numeric_limits<uint32_t>::max() ||
          position > std::numeric_limits<uint32_t>::max())
        fail("KV output-slot schedule exceeds the adapter ABI");
      slot_rows.push_back(static_cast<uint32_t>(rows));
      slot_positions.push_back(static_cast<uint32_t>(position));
    };
    if (chunk_ppl_mode()) {
      const size_t scheduled_tokens = chunk_canary_mode() ? config_.chunk_size : input_ids_.size();
      for (size_t position = 0; position < scheduled_tokens; position += config_.chunk_size)
        prepare_slot(config_.chunk_size, position);
    } else {
      prepare_slot(config_.prefill_tokens, 0);
      for (size_t decode = 0; decode < decode_steps_; ++decode)
        prepare_slot(1, config_.prefill_tokens + decode);
    }
#endif
    std::cout << "TQ_EXECUTION_PLAN name="
              << options_.decoder_execution_plan
              << " kv_encode_granularity=" << (layer_append ? "layer" : "head")
              << " attention_granularity=" << (head_attention ? "head" : "layer")
              << " kv_encode_executes_per_layer="
              << (layer_append ? 1 : config_.kv_heads * 2)
              << " kv_encode_op_scope="
              << (layer_append ? "all-head" : "single-head")
              << " kv_encode_ops_per_graph=1"
              << " attention_executes_per_layer="
              << (head_attention ? config_.query_heads : 1)
              << " fusion="
              << (decoder_layer_mode() ? "decoder-layer" :
                  fused_ea_attention ? "encode-append-attention" : "none")
              << " pid=" << getpid() << '\n';
#ifdef TQ_WITH_HTP_APPEND
    HtpAppendAdapterGuard adapter_guard;
    if (options_.kv_append_backend == "htp") {
      // One configure for the whole run; the guard shuts the adapter down on
      // every exit path.  The adapter reuses one QNN session per allocation
      // identity, verified by the sessions counter at the end of the run.
      const std::string& adapter_dir = options_.kv_append_adapter_dir;
      // When both custom ops run on HTP, append owns the single custom-op QNN
      // runtime and must register the combined attention ARM package (which is
      // a strict superset containing append + attention op definitions).  The
      // attention adapter then borrows this runtime after append prepare.  A
      // third backend crashes QAIRT 2.48 while registering the duplicate
      // exampleInterfaceProvider, so joint mode is deliberately two-backend:
      // one linear runtime plus one shared custom-op runtime.
      const bool joint_htp_attention = options_.attention_backend == "htp";
      const std::string arm_pkg =
          options_.decoder_backend == "htp"
              ? options_.decoder_adapter_dir + "/libOpPkgExample_arm.so"
              : joint_htp_attention
              ? options_.attention_adapter_dir + "/libOpPkgExample_arm.so"
              : adapter_dir + "/libOpPkgExample_arm.so";
      // The prefill append model is row-shape specific (its token dimension is
      // baked in), so it is selected by the row count this profile actually
      // issues: chunk_size for chunk_ppl_128, prefill_tokens otherwise.
      const std::string prefill_rows = std::to_string(
          chunk_ppl_mode() ? config_.chunk_size : config_.prefill_tokens);
      const std::string fp16_decode = adapter_dir + "/libqnn_tqkv_decode.so";
      const std::string fp16_prefill =
          adapter_dir + "/libqnn_tqkv_prefill_r" + prefill_rows + ".so";
      const std::string tq4_decode = adapter_dir + "/libqnn_tq4_decode.so";
      const std::string tq4_prefill =
          adapter_dir + "/libqnn_tq4_prefill_r" + prefill_rows + ".so";
      // The adapter owns a SECOND backend handle from the same (single)
      // libQnnHtp.so, with its own op-package registrations and context.  In
      // joint mode attention borrows this backend rather than creating a third.
      // device/tq_two_backend_probe.cpp proves on hardware that this coexists
      // with all eight resident Phase-2 contexts in both creation orders, so
      // the prebuilt contexts are NOT regenerated.  The V81 skel is resolved by
      // basename through ADSP_LIBRARY_PATH, which the device script extends
      // with the adapter directory.
      if (tq_kv_append_htp_configure(
              backend_path_.c_str(), arm_pkg.c_str(),
              "libOpPkgExample_v81skel.so", fp16_decode.c_str(),
              fp16_prefill.c_str(), tq4_decode.c_str(),
              tq4_prefill.c_str()) != TQ_STATUS_OK) {
        fail("HTP KV append adapter configuration failed");
      }
      if (layer_append) {
        const std::string& layer_dir = options_.attention_adapter_dir;
        const std::string layer_fp16_decode =
            layer_dir + "/libqnn_tqea_layer_fp16_decode.so";
        const std::string layer_fp16_prefill =
            layer_dir + "/libqnn_tqea_layer_fp16_prefill_r" + prefill_rows +
            ".so";
        const std::string layer_tq4_decode =
            layer_dir + "/libqnn_tqea_layer_tq4_decode.so";
        const std::string layer_tq4_prefill =
            layer_dir + "/libqnn_tqea_layer_tq4_prefill_r" + prefill_rows +
            ".so";
        if (tq_kv_append_htp_configure_layer_models(
                layer_fp16_decode.c_str(), layer_fp16_prefill.c_str(),
                layer_tq4_decode.c_str(), layer_tq4_prefill.c_str()) !=
            TQ_STATUS_OK) {
          fail("HTP layer KV append model configuration failed");
        }
      }
      if (tq_kv_append_htp_set_granularity(
              layer_append ? TQ_EXECUTION_GRANULARITY_LAYER
                           : TQ_EXECUTION_GRANULARITY_HEAD) != TQ_STATUS_OK) {
        fail("HTP KV append granularity configuration failed");
      }
      adapter_guard.active = true;
      tq_kv_append_htp_reset_counters();
      std::cout << "KV_APPEND_ADAPTER_READY backend=htp adapter_dir="
                << adapter_dir << " v81_package=libOpPkgExample_v81skel.so"
                << " pid=" << getpid() << '\n';
    }
#endif  // TQ_WITH_HTP_APPEND
#ifdef TQ_WITH_HTP_ATTENTION
    HtpAttentionAdapterGuard attention_adapter_guard;
    if (options_.attention_backend == "htp" &&
        options_.kv_append_backend != "htp") {
      const std::string& adapter_dir = options_.attention_adapter_dir;
      const std::string arm_pkg = adapter_dir + "/libOpPkgExample_arm.so";
      const std::string prefill_rows = std::to_string(
          chunk_ppl_mode() ? config_.chunk_size : config_.prefill_tokens);
      const std::string fp16_decode =
          adapter_dir + "/libqnn_tqattn_fp16_decode.so";
      const std::string fp16_prefill =
          adapter_dir + "/libqnn_tqattn_fp16_prefill_r" + prefill_rows + ".so";
      const std::string tq4_decode =
          adapter_dir + "/libqnn_tqattn_tq4_decode.so";
      const std::string tq4_prefill =
          adapter_dir + "/libqnn_tqattn_tq4_prefill_r" + prefill_rows + ".so";
      std::array<char, 512> configure_error{};
      const uint32_t configure_status = tq_decode_attention_htp_configure(
          backend_path_.c_str(), arm_pkg.c_str(),
          "libOpPkgExample_v81skel.so", fp16_decode.c_str(),
          fp16_prefill.c_str(), tq4_decode.c_str(), tq4_prefill.c_str(),
          configure_error.data(), configure_error.size());
      if (configure_status != TQ_STATUS_OK) {
        fail("HTP attention adapter configuration failed: " +
             std::string(configure_error.data()));
      }
      if (tq_decode_attention_htp_set_granularity(
              head_attention ? TQ_EXECUTION_GRANULARITY_HEAD
                             : TQ_EXECUTION_GRANULARITY_LAYER) != TQ_STATUS_OK) {
        fail("HTP attention granularity configuration failed");
      }
      attention_adapter_guard.active = true;
      tq_decode_attention_htp_reset_counters();
      std::cout << "ATTENTION_ADAPTER_READY backend=htp adapter_dir="
                << adapter_dir << " v81_package=libOpPkgExample_v81skel.so"
                << " runtime=owned"
                << " dispatch="
                << (head_attention ? "one_query_head" : "one_layer_all_heads")
                << " kv_access=direct_packed_tiles"
                << " softmax=online pid=" << getpid() << '\n';
    }
#endif  // TQ_WITH_HTP_ATTENTION
#ifdef TQ_WITH_HTP_DECODER
    // Declared after the attention guard: reverse destruction tears down
    // decoder workspace handles first, attention second, append owner third,
    // and only then releases the KV rpcmem allocation.
    HtpDecoderResidentGuard decoder_resident_guard;
    // Declared after decoder_resident_guard so reverse destruction first
    // removes the main-runtime memhandles that point into decoder rpcmem.
    ResidentLinearBindingGuard resident_linear_binding_guard{
        &runtime, options_.decoder_backend == "htp"};
    HtpDecoderLayerGuard decoder_layer_guard;
#endif
#ifdef TQ_WITH_HTP_APPEND
    if (options_.kv_append_backend == "htp") {
      // Build the adapter's backend, context, graph and persistent input
      // buffers NOW -- before the decode loop runs a single linear graph.
      // Creating the second backend after HTP execution has started fails at
      // QnnContext_create; device/tq_two_backend_probe.cpp shows the
      // pre-execution order is the one that works.
      const TqKvBufferDescriptor prepare_buffer = cache->buffer_descriptor();
      // Every append row shape this run will issue must have its graph and
      // input buffers built now, while no linear graph has executed yet.
      std::vector<size_t> prepare_rows;
      if (chunk_ppl_mode()) {
        prepare_rows.push_back(config_.chunk_size);
      } else {
        prepare_rows.push_back(config_.prefill_tokens);
        if (decode_steps_ != 0) prepare_rows.push_back(1);
      }
      for (const size_t rows : prepare_rows) {
        if (rows == 0) fail("HTP KV append preparation got an empty row shape");
        std::array<char, 512> prepare_error{};
        const uint32_t prepare_status = layer_append
            ? tq_kv_append_htp_prepare_layer(
                  prepare_buffer.allocation_identity, prepare_buffer.encoding,
                  static_cast<uint32_t>(rows),
                  static_cast<uint32_t>(config_.kv_heads),
                  static_cast<uint32_t>(config_.head_dim),
                  prepare_error.data(), prepare_error.size())
            : tq_kv_append_htp_prepare(
                  prepare_buffer.allocation_identity, prepare_buffer.encoding,
                  static_cast<uint32_t>(rows),
                  static_cast<uint32_t>(config_.head_dim),
                  prepare_error.data(), prepare_error.size());
        if (prepare_status != TQ_STATUS_OK) {
          fail("HTP KV append adapter preparation failed (rows=" +
               std::to_string(rows) + "): " + std::string(prepare_error.data()));
        }
        std::cout << "KV_APPEND_ADAPTER_PREPARED backend=htp encoding="
                  << prepare_buffer.encoding << " rows=" << rows
                  << " head_dim=" << config_.head_dim << " allocation_identity="
                  << prepare_buffer.allocation_identity << " pid=" << getpid()
                  << '\n';
      }
      if (layer_append && !fused_ea_attention) {
        std::array<char, 512> slot_error{};
        const uint64_t slot_budget = options_.decode_benchmark
            ? static_cast<uint64_t>(slot_rows.size()) * config_.layers * (options_.kv_mode == "fp16" ? 16 : 32)
            : UINT64_C(65536);
        if (tq_kv_append_htp_prepare_layer_slots_budgeted(
                &prepare_buffer, slot_rows.data(), slot_positions.data(),
                static_cast<uint32_t>(slot_rows.size()), slot_budget, slot_error.data(),
                slot_error.size()) != TQ_STATUS_OK)
          fail("HTP layer append output-slot preparation failed: " + std::string(slot_error.data()));
      }
#ifdef TQ_WITH_HTP_ATTENTION
      if (options_.attention_backend == "htp") {
        // Append now owns a fully prepared custom-op backend registered with
        // the combined ARM package/unified V81 skel.  Borrow it for attention
        // instead of registering the same provider on a third QNN backend.
        const void* shared_provider = nullptr;
        void* shared_backend = nullptr;
        void* shared_device = nullptr;
        HtpAppendRuntimeLeaseGuard runtime_lease_guard;
        std::array<char, 512> borrow_error{};
        const uint32_t borrow_status = tq_kv_append_htp_borrow_runtime(
            prepare_buffer.allocation_identity, &shared_provider,
            &shared_backend, &shared_device, borrow_error.data(),
            borrow_error.size());
        if (borrow_status != TQ_STATUS_OK) {
          fail("cannot borrow prepared HTP append runtime for attention: " +
               std::string(borrow_error.data()));
        }
        runtime_lease_guard.backend_handle = shared_backend;
        runtime_lease_guard.active = true;
        const std::string& attention_dir = options_.attention_adapter_dir;
        const std::string prefill_rows = std::to_string(
            chunk_ppl_mode() ? config_.chunk_size : config_.prefill_tokens);
        const std::string fp16_decode =
            attention_dir + "/libqnn_tqattn_fp16_decode.so";
        const std::string fp16_prefill =
            attention_dir + "/libqnn_tqattn_fp16_prefill_r" + prefill_rows +
            ".so";
        const std::string tq4_decode =
            attention_dir + "/libqnn_tqattn_tq4_decode.so";
        const std::string tq4_prefill =
            attention_dir + "/libqnn_tqattn_tq4_prefill_r" + prefill_rows +
            ".so";
        std::array<char, 512> configure_error{};
        const uint32_t configure_status =
            tq_decode_attention_htp_configure_shared(
                shared_provider, shared_backend, shared_device,
                fp16_decode.c_str(), fp16_prefill.c_str(),
                tq4_decode.c_str(), tq4_prefill.c_str(),
                configure_error.data(), configure_error.size());
        if (configure_status != TQ_STATUS_OK) {
          fail("shared HTP attention adapter configuration failed: " +
               std::string(configure_error.data()));
        }
        if (fused_ea_attention) {
          const std::string fused_tq4_decode =
              attention_dir + "/libqnn_tqea_attention_tq4_decode.so";
          const std::string fused_tq4_prefill =
              attention_dir + "/libqnn_tqea_attention_tq4_prefill_r" +
              prefill_rows + ".so";
          if (tq_decode_attention_htp_configure_fused_tq4(
                  fused_tq4_decode.c_str(), fused_tq4_prefill.c_str()) !=
              TQ_STATUS_OK) {
            fail("shared fused Encode-Append-Attention model "
                 "configuration failed");
          }
        }
        if (tq_decode_attention_htp_set_granularity(
                head_attention ? TQ_EXECUTION_GRANULARITY_HEAD
                               : TQ_EXECUTION_GRANULARITY_LAYER) != TQ_STATUS_OK) {
          fail("shared HTP attention granularity configuration failed");
        }
        // configure_shared() adopted the lease and releases it only after all
        // attention contexts/memhandles are destroyed during shutdown.
        runtime_lease_guard.active = false;
        attention_adapter_guard.active = true;
        tq_decode_attention_htp_reset_counters();
        std::cout << "ATTENTION_ADAPTER_READY backend=htp adapter_dir="
                  << attention_dir
                  << " v81_package=libOpPkgExample_v81skel.so"
                  << " runtime=shared_append"
                  << " dispatch="
                  << (fused_ea_attention
                          ? "one_layer_fused_encode_append_attention"
                          : head_attention ? "one_query_head"
                                           : "one_layer_all_heads")
                  << " kv_access=direct_packed_tiles softmax=online pid="
                  << getpid() << '\n';
      }
#endif  // TQ_WITH_HTP_ATTENTION
#ifdef TQ_WITH_HTP_DECODER
      if (options_.decoder_backend == "htp") {
        const void* shared_provider = nullptr;
        void* shared_backend = nullptr;
        void* shared_device = nullptr;
        HtpAppendRuntimeLeaseGuard runtime_lease_guard;
        std::array<char, 512> borrow_error{};
        const uint32_t borrow_status = tq_kv_append_htp_borrow_runtime(
            prepare_buffer.allocation_identity, &shared_provider,
            &shared_backend, &shared_device, borrow_error.data(),
            borrow_error.size());
        if (borrow_status != TQ_STATUS_OK) {
          fail("cannot borrow prepared HTP append runtime for decoder: " +
               std::string(borrow_error.data()));
        }
        runtime_lease_guard.backend_handle = shared_backend;
        runtime_lease_guard.active = true;
        const std::string prefill_rows = std::to_string(
            chunk_ppl_mode() ? config_.chunk_size : config_.prefill_tokens);
        const std::string decode_model =
            options_.decoder_adapter_dir + "/libqnn_tqdecoder_decode.so";
        const std::string prefill_model =
            options_.decoder_adapter_dir + "/libqnn_tqdecoder_prefill_r" +
            prefill_rows + ".so";
        std::array<char, 512> configure_error{};
        const uint32_t configure_status =
            tq_decoder_resident_htp_configure_shared(
                shared_provider, shared_backend, shared_device,
                shared_backend, decode_model.c_str(), prefill_model.c_str(),
                configure_error.data(), configure_error.size());
        if (configure_status != TQ_STATUS_OK) {
          fail("shared HTP decoder adapter configuration failed: " +
               std::string(configure_error.data()));
        }
        runtime_lease_guard.active = false;
        decoder_resident_guard.active = true;
        if (decoder_layer_mode() && tq_decoder_layer_htp_configure_shared(
                shared_provider, shared_backend, shared_device, system_path_.c_str(),
                configure_error.data(), configure_error.size()) != TQ_STATUS_OK) {
          fail("decoder-layer configuration failed: " + std::string(configure_error.data()));
        }
        if (decoder_layer_mode() && tq_decoder_layer_htp_set_split(
                options_.decoder_execution_plan == "decoder-layer-separate-encode-attention" ? 1U : 0U)
                != TQ_STATUS_OK)
          fail("decoder-layer execution-plan selection failed");
        std::cout << "DECODER_ADAPTER_READY backend=htp adapter_dir="
                  << options_.decoder_adapter_dir
                  << " runtime=shared_append hidden_storage=rpcmem"
                  << " cpu_elementwise_fallback=0 pid=" << getpid() << '\n';
      }
#endif  // TQ_WITH_HTP_DECODER
    }
#endif  // TQ_WITH_HTP_APPEND
#ifdef TQ_WITH_HTP_ATTENTION
    if (options_.attention_backend == "htp") {
      // Register complete K/V (and TQ4 norm) planes persistently and build
      // every fixed row-shape graph before any linear graph executes.  No
      // token/head slot is registered inside the decode loop.
      const TqKvBufferDescriptor prepare_buffer = cache->buffer_descriptor();
      std::vector<uint32_t> prepare_rows;
      if (chunk_ppl_mode()) {
        if (config_.chunk_size == 0 ||
            config_.chunk_size > std::numeric_limits<uint32_t>::max()) {
          fail("HTP attention preparation got an invalid chunk row shape");
        }
        prepare_rows.push_back(static_cast<uint32_t>(config_.chunk_size));
      } else {
        if (config_.prefill_tokens == 0 ||
            config_.prefill_tokens > std::numeric_limits<uint32_t>::max()) {
          fail("HTP attention preparation got an invalid prefill row shape");
        }
        prepare_rows.push_back(static_cast<uint32_t>(config_.prefill_tokens));
        if (decode_steps_ != 0 && prepare_rows.front() != UINT32_C(1)) {
          prepare_rows.push_back(UINT32_C(1));
        }
      }
      if (config_.query_heads > std::numeric_limits<uint32_t>::max() ||
          prepare_rows.size() > std::numeric_limits<uint32_t>::max()) {
        fail("HTP attention preparation exceeds the native ABI");
      }
      std::array<char, 512> prepare_error{};
      const uint32_t prepare_status = tq_decode_attention_htp_prepare(
          &prepare_buffer, static_cast<uint32_t>(config_.query_heads),
          prepare_rows.data(), static_cast<uint32_t>(prepare_rows.size()),
          prepare_error.data(), prepare_error.size());
      if (prepare_status != TQ_STATUS_OK) {
        fail("HTP attention adapter preparation failed: " +
             std::string(prepare_error.data()));
      }
      if (fused_ea_attention && !decoder_layer_mode()) {
        std::array<char, 512> slot_error{};
        if (tq_encode_append_attention_htp_prepare_slots(
                &prepare_buffer, slot_rows.data(), slot_positions.data(),
                static_cast<uint32_t>(slot_rows.size()), slot_error.data(),
                slot_error.size()) != TQ_STATUS_OK)
          fail("HTP fused attention output-slot preparation failed: " + std::string(slot_error.data()));
      }
      for (const uint32_t rows : prepare_rows) {
        std::cout << "ATTENTION_ADAPTER_PREPARED backend=htp encoding="
                  << prepare_buffer.encoding << " rows=" << rows
                  << " query_heads=" << config_.query_heads
                  << " kv_heads=" << config_.kv_heads
                  << " head_dim=" << config_.head_dim
                  << " allocation_identity="
                  << prepare_buffer.allocation_identity << " pid=" << getpid()
                  << '\n';
      }
    }
#endif  // TQ_WITH_HTP_ATTENTION
#ifdef TQ_WITH_HTP_DECODER
    if (options_.decoder_backend == "htp") {
      std::vector<uint32_t> prepare_rows;
      if (chunk_ppl_mode()) {
        prepare_rows.push_back(static_cast<uint32_t>(config_.chunk_size));
      } else {
        prepare_rows.push_back(static_cast<uint32_t>(config_.prefill_tokens));
        if (decode_steps_ != 0 && prepare_rows.front() != UINT32_C(1)) {
          prepare_rows.push_back(UINT32_C(1));
        }
      }
      std::vector<TqDecoderLayerWeights> weights(config_.layers);
      for (size_t layer = 0; layer < config_.layers; ++layer) {
        const LayerConstants& source = layer_constants_[layer];
        weights[layer] = TqDecoderLayerWeights{
            TqConstTensorF32{source.input_norm.data(),
                             static_cast<uint64_t>(source.input_norm.size())},
            TqConstTensorF32{source.post_norm.data(),
                             static_cast<uint64_t>(source.post_norm.size())},
            TqConstTensorF32{source.q_norm.data(),
                             static_cast<uint64_t>(source.q_norm.size())},
            TqConstTensorF32{source.k_norm.data(),
                             static_cast<uint64_t>(source.k_norm.size())}};
      }
      std::array<char, 512> prepare_error{};
      const uint32_t prepare_status = tq_decoder_resident_htp_prepare(
          static_cast<uint32_t>(config_.layers),
          static_cast<uint32_t>(config_.hidden_size),
          static_cast<uint32_t>(config_.intermediate_size),
          static_cast<uint32_t>(config_.query_heads),
          static_cast<uint32_t>(config_.kv_heads),
          static_cast<uint32_t>(config_.head_dim),
          static_cast<uint32_t>(config_.vocab_size), config_.rms_epsilon,
          config_.rope_theta, weights.data(),
          TqConstTensorF32{final_norm_.data(),
                           static_cast<uint64_t>(final_norm_.size())},
          prepare_rows.data(), static_cast<uint32_t>(prepare_rows.size()),
          prepare_error.data(), prepare_error.size());
      if (prepare_status != TQ_STATUS_OK) {
        fail("HTP resident decoder preparation failed: " +
             std::string(prepare_error.data()));
      }
      auto register_graph_set = [&](uint32_t rows,
                                    const std::vector<LayerGraphSpecs>& graphs,
                                    const GraphSpec& lm_graph) {
        TqDecoderWorkspaceDescriptor workspace{};
        workspace.struct_version = TQ_DECODER_RESIDENT_API_VERSION;
        workspace.struct_bytes = sizeof(workspace);
        std::array<char, 512> workspace_error{};
        if (tq_decoder_resident_htp_workspace(
                rows, &workspace, workspace_error.data(),
                workspace_error.size()) != TQ_STATUS_OK) {
          fail("cannot query resident decoder workspace: " +
               std::string(workspace_error.data()));
        }
        for (const LayerGraphSpecs& layer : graphs) {
          if (decoder_layer_mode()) break;
          runtime.prepare_resident(layer.q, workspace, workspace.attention_norm,
                                   workspace.q_projection);
          runtime.prepare_resident(layer.k, workspace, workspace.attention_norm,
                                   workspace.k_projection);
          runtime.prepare_resident(layer.v, workspace, workspace.attention_norm,
                                   workspace.v_projection);
          runtime.prepare_resident(layer.o, workspace,
                                   workspace.attention_context_fp16,
                                   workspace.attention_branch);
          runtime.prepare_resident(layer.gate, workspace, workspace.mlp_norm,
                                   workspace.gate);
          runtime.prepare_resident(layer.up, workspace, workspace.mlp_norm,
                                   workspace.up);
          runtime.prepare_resident(layer.down, workspace, workspace.gated,
                                   workspace.down);
        }
        runtime.prepare_resident(lm_graph, workspace, workspace.final_norm,
                                 workspace.logits);
        resident_workspaces_.emplace(rows, workspace);
        if (decoder_layer_mode()) {
          const TqKvBufferDescriptor kv = cache->buffer_descriptor();
          const std::string context_dir = options_.decoder_adapter_dir + "/decoder_layer";
          const uint32_t first_position = rows == 1 && !chunk_ppl_mode()
              ? static_cast<uint32_t>(config_.prefill_tokens) : 0;
          const uint32_t slots = chunk_ppl_mode()
              ? static_cast<uint32_t>(cache->capacity() / rows)
              : rows == 1 ? static_cast<uint32_t>(decode_steps_) : 1;
          if (tq_decoder_layer_htp_prepare_positions(
                  context_dir.c_str(), static_cast<uint32_t>(config_.layers), rows,
                  first_position, slots, &workspace, &kv,
                  workspace_error.data(), workspace_error.size()) != TQ_STATUS_OK) {
            fail("decoder-layer preparation failed: " + std::string(workspace_error.data()));
          }
        }
        std::cout << "DECODER_WORKSPACE_PREPARED rows=" << rows
                  << " allocation_identity=" << workspace.allocation_identity
                  << " allocation_bytes=" << workspace.allocation_bytes
                  << " linear_graphs=" << (decoder_layer_mode() ? 1 : graphs.size() * kLinearsPerLayer + 1)
                  << " pid=" << getpid() << '\n';
      };
      if (chunk_ppl_mode()) {
        register_graph_set(static_cast<uint32_t>(config_.chunk_size),
                           prefill_graphs_, prefill_lm_);
      } else {
        register_graph_set(static_cast<uint32_t>(config_.prefill_tokens),
                           prefill_graphs_, prefill_lm_);
        if (decode_steps_ != 0 && config_.prefill_tokens != 1) {
          register_graph_set(UINT32_C(1), decode_graphs_, decode_lm_);
        }
      }
      tq_decoder_resident_htp_reset_counters();
    }
#endif  // TQ_WITH_HTP_DECODER
    for (size_t layer = 0; layer < config_.layers; ++layer) {
      if (cache->sequence(layer) != 0) {
        fail("full-model run requires a fresh zero-length KV cache; remove cache-path");
      }
    }
    std::cout << "KV_READY layers=" << config_.layers << " capacity="
              << cache->capacity() << " bytes=" << cache->bytes()
              << " inode=" << cache->inode() << " pid=" << getpid() << '\n';
    std::cout << "KV_MODE_READY mode=" << cache->mode()
              << " token_mode=" << options_.token_mode << " layers=" << config_.layers
              << " capacity=" << cache->capacity() << " bytes=" << cache->bytes()
              << " inode=" << cache->inode() << " path=" << cache_path_relative_
              << " pid=" << getpid() << '\n';
    const TqKvBufferDescriptor initial_kv_buffer =
        cache->buffer_descriptor();
    validate_tq_kv_buffer_descriptor(initial_kv_buffer);
    if (initial_kv_buffer.allocation_identity != cache->inode() ||
        initial_kv_buffer.allocation_bytes != cache->bytes() ||
        std::string(tq_kv_mode(initial_kv_buffer)) != cache->mode() ||
        kv_append_kernel_ == nullptr || decode_attention_kernel_ == nullptr) {
      fail("custom-op dispatcher does not reference the application KV allocation");
    }
    std::cout << "TQ_CUSTOM_OP_ABI identity=" << kExpectedKvAttentionAbi
              << " version=" << TQ_CUSTOM_OP_API_VERSION
              << " semantics=current_packed append_backend="
              << options_.kv_append_backend
              << " attention_backend=" << options_.attention_backend
              << " single_allocation=1"
              << " kv_backing="
              << (cache->backing() == KvBacking::kRpcmem ? "rpcmem" : "file")
              << " allocation_identity="
              << initial_kv_buffer.allocation_identity << " pid=" << getpid()
              << '\n';

    uint64_t ttft_ns = 0;
    if (benchmark_metrics) {
      uint64_t workspace_bytes = 0;
#ifdef TQ_WITH_HTP_DECODER
      for (const auto& item : resident_workspaces_)
        workspace_bytes += item.second.allocation_bytes;
#endif
      std::cout << "BENCH_ALLOCATION kv_bytes=" << cache->bytes()
                << " workspace_bytes=" << workspace_bytes
                << " coverage=application_kv_and_decoder_workspace_subset"
                << " additive_to_rss=0 pid=" << getpid() << '\n';
      std::cout << "BENCH_PREP_COPY available=0 reason=adapter_setup_copies_not_instrumented"
                << " pid=" << getpid() << '\n';
      benchmark_metrics->phase("inference");
    }
    uint64_t decode_total_ns = 0;
    if (options_.decode_benchmark) {
#ifdef TQ_WITH_HTP_DECODER
      run_decode_benchmark(&runtime, cache.get());
      return;
#else
      fail("decode benchmark requires the HTP decoder build");
#endif
    }
    size_t final_tokens = 0;
    size_t expected_executes = 0;
    bool require_prior_reads = false;
    if (chunk_canary_mode()) {
      constexpr size_t kCanaryChunks = 1;
      const size_t canary_input_tokens = config_.chunk_size;
      const size_t diagnostic_targets = config_.chunk_size - 1;
      std::cout << "CHUNK_CANARY_MODE profile=" << config_.execution_profile
                << " chunk_size=" << config_.chunk_size
                << " chunk_limit=" << kCanaryChunks
                << " input_tokens=" << canary_input_tokens
                << " diagnostic_targets=" << diagnostic_targets
                << " ppl_eligible=0 pid=" << getpid() << '\n';
      const auto end = input_ids_.begin() +
                       static_cast<std::vector<int32_t>::difference_type>(
                           config_.chunk_size);
      const std::vector<int32_t> tokens(input_ids_.begin(), end);
      const std::string step = "chunk_000";
      (void)run_step(&runtime, cache.get(), step, tokens, 0,
                     prefill_graphs_, prefill_lm_);
      const std::string relative =
          output_dir_relative_ + "/" + step + "_logits.f32";
      std::cout << "CHUNK_CANARY_LOGITS step=" << step
                << " chunk=0 position=0 rows=" << config_.chunk_size
                << " diagnostic_rows=" << diagnostic_targets
                << " target_start=1 target_stop=" << canary_input_tokens
                << " path=" << relative << " mode=" << cache->mode()
                << " ppl_eligible=0 pid=" << getpid() << '\n';
      final_tokens = canary_input_tokens;
      expected_executes = config_.layers * kLinearsPerLayer + 1;
      // A single position-zero chunk has no previously committed chunk.  The
      // causal relationships inside M=128 are still exercised by the fused
      // attention op, but the prior-chunk counter is correctly zero.
      require_prior_reads = false;
      std::cout << "CHUNK_CANARY_SUMMARY chunks=" << kCanaryChunks
                << " input_tokens=" << canary_input_tokens
                << " diagnostic_targets=" << diagnostic_targets
                << " final_cache_tokens=" << final_tokens
                << " unscored_logits=1 ppl_eligible=0 mode=" << cache->mode()
                << " pid=" << getpid() << '\n';
    } else if (chunk_ppl_mode()) {
      std::cout << "CHUNK_PPL_MODE profile=" << config_.execution_profile
                << " chunk_size=" << config_.chunk_size
                << " chunks=" << kChunkPplSteps
                << " input_tokens=" << config_.input_tokens
                << " targets=" << config_.target_tokens
                << " last_chunk_scored_rows="
                << (config_.target_tokens -
                    checked_mul(kChunkPplSteps - 1, config_.chunk_size,
                                "last chunk target offset"))
                << " pid=" << getpid() << '\n';
      size_t scored_total = 0;
      for (size_t chunk = 0; chunk < kChunkPplSteps; ++chunk) {
        const size_t position = checked_mul(chunk, config_.chunk_size,
                                            "chunk-PPL position");
        const auto begin = input_ids_.begin() +
                           static_cast<std::vector<int32_t>::difference_type>(position);
        const auto end = begin +
                         static_cast<std::vector<int32_t>::difference_type>(
                             config_.chunk_size);
        const std::vector<int32_t> tokens(begin, end);
        const std::string step = "chunk_" + three_digits(chunk);
        (void)run_step(&runtime, cache.get(), step, tokens, position,
                       prefill_graphs_, prefill_lm_);
        const size_t remaining_targets = config_.target_tokens - scored_total;
        // The full 128-row output is retained for provenance.  The scorer uses
        // this marker to ignore only row 127 of the final chunk.
        const size_t scored_rows = std::min(config_.chunk_size, remaining_targets);
        const size_t target_start = checked_add_u64(
            static_cast<uint64_t>(position), UINT64_C(1),
            "chunk-PPL target start");
        const size_t target_stop = checked_add_u64(
            static_cast<uint64_t>(target_start),
            static_cast<uint64_t>(scored_rows), "chunk-PPL target stop");
        scored_total = checked_add_u64(
            static_cast<uint64_t>(scored_total),
            static_cast<uint64_t>(scored_rows), "chunk-PPL scored rows");
        const std::string relative =
            output_dir_relative_ + "/" + step + "_logits.f32";
        std::cout << "CHUNK_PPL_LOGITS step=" << step
                  << " chunk=" << chunk << " position=" << position
                  << " rows=" << config_.chunk_size
                  << " scored_rows=" << scored_rows
                  << " target_start=" << target_start
                  << " target_stop=" << target_stop
                  << " path=" << relative << " mode=" << cache->mode()
                  << " pid=" << getpid() << '\n';
      }
      if (scored_total != config_.target_tokens) {
        fail("chunk-PPL scored row count differs from its plan");
      }
      final_tokens = config_.input_tokens;
      expected_executes = checked_mul(
          config_.layers * kLinearsPerLayer + 1, kChunkPplSteps,
          "chunk-PPL HTP graph executions");
      require_prior_reads = true;
      std::cout << "CHUNK_PPL_SUMMARY chunks=" << kChunkPplSteps
                << " input_tokens=" << config_.input_tokens
                << " targets=" << scored_total
                << " final_cache_tokens=" << final_tokens
                << " unscored_logits=1 mode=" << cache->mode()
                << " pid=" << getpid() << '\n';
    } else {
      const auto prompt_end = input_ids_.begin() +
                              static_cast<std::vector<int32_t>::difference_type>(
                                  config_.prefill_tokens);
      const std::vector<int32_t> prompt(input_ids_.begin(), prompt_end);
      StepResult previous = run_step(&runtime, cache.get(), "prefill", prompt, 0,
                                     prefill_graphs_, prefill_lm_);
      ttft_ns = options_.performance ? previous.duration_ns : 0;
      std::vector<int32_t> predictions;
      predictions.reserve(decode_steps_ + 1);
      predictions.push_back(previous.argmax);
      std::string previous_step = "prefill";
      for (size_t decode = 0; decode < decode_steps_; ++decode) {
        const std::string step = "decode_" + three_digits(decode);
        const int32_t input_token = options_.token_mode == "greedy"
                                        ? previous.argmax
                                        : input_ids_[config_.prefill_tokens + decode];
        if (!options_.performance) {
          std::cout << "TOKEN_FEEDBACK step=" << step << " input_token=" << input_token
                    << " source="
                    << (options_.token_mode == "greedy" ? "argmax" : "teacher")
                    << " previous_step=" << previous_step
                    << " previous_token=" << previous.argmax << " mode=" << cache->mode()
                    << " token_mode=" << options_.token_mode << " pid=" << getpid() << '\n';
        }
        previous = run_step(&runtime, cache.get(), step, {input_token},
                            config_.prefill_tokens + decode, decode_graphs_, decode_lm_);
        if (options_.performance) {
          decode_total_ns = checked_add_u64(
              decode_total_ns, previous.duration_ns, "Phase-7 decode total");
        }
        predictions.push_back(previous.argmax);
        previous_step = step;
      }
      if (!options_.performance) {
        const std::string prediction_relative =
            output_dir_relative_ + "/predicted_tokens.i32";
        write_i32(plan_.root() + "/" + prediction_relative, predictions);
        std::cout << "TOKEN_SEQUENCE count=" << predictions.size()
                  << " path=" << prediction_relative << " mode=" << cache->mode()
                  << " token_mode=" << options_.token_mode << " pid=" << getpid() << '\n';
      }
      final_tokens = config_.prefill_tokens + decode_steps_;
      expected_executes =
          config_.layers * kLinearsPerLayer * (1 + decode_steps_) + 1 + decode_steps_;
      require_prior_reads = decode_steps_ != 0;
    }

    const PerformanceTimePoint flush_started = PerformanceClock::now();
    if (benchmark_metrics) benchmark_metrics->phase("postrun");
    cache->flush();
    if (cache->backing() == KvBacking::kRpcmem) {
      // Post-run verification snapshot: written once after execution, clearly
      // separated from runtime staging (which stays at zero copies).  It makes
      // the rpcmem allocation pullable/hashable exactly like the file store.
      cache->snapshot_to(cache_path_);
      std::cout << "KV_POST_RUN_SNAPSHOT path=" << cache_path_relative_
                << " bytes=" << cache->bytes()
                << " runtime_staging_copies=0 pid=" << getpid() << '\n';
    }
    const PerformanceTimePoint flush_finished = PerformanceClock::now();
    for (size_t layer = 0; layer < config_.layers; ++layer) {
      if (cache->sequence(layer) != final_tokens) {
        fail("a decoder layer has an incomplete KV cache");
      }
    }
    if (decoder_layer_mode()) {
      expected_executes /= config_.layers * kLinearsPerLayer + 1;
    }
    if (runtime.execute_count() != expected_executes) {
      fail("HTP graph execution count mismatch");
    }
    // ---- Phase-3D/4 backend evidence (fail-closed) ------------------------
    const uint64_t appends_expected = kv_append_stats_.cpu_append_calls +
                                      kv_append_stats_.htp_append_calls;
    const uint64_t attentions_expected =
        kv_append_stats_.cpu_attention_calls +
        kv_append_stats_.htp_attention_calls;
    if (attentions_expected != appends_expected) {
      fail("attention call count differs from KV append call count");
    }
    if (options_.kv_append_backend == "htp") {
#ifdef TQ_WITH_HTP_APPEND
      if (kv_append_stats_.cpu_append_calls != 0) {
        fail("HTP append backend fell back to the CPU kernel");
      }
      uint64_t adapter_calls = 0, adapter_executes = 0, adapter_input_copies = 0;
      uint64_t adapter_input_copy_bytes = 0, adapter_staging = 0;
      uint64_t adapter_persistent_regs = 0, adapter_transient_regs = 0;
      uint64_t adapter_rejected = 0, adapter_sessions = 0;
      tq_kv_append_htp_counters(&adapter_calls, &adapter_executes,
                                &adapter_input_copies, &adapter_input_copy_bytes,
                                &adapter_staging, &adapter_persistent_regs,
                                &adapter_transient_regs, &adapter_rejected);
      tq_kv_append_htp_sessions(&adapter_sessions);
      const uint64_t append_executes_per_call =
          fused_ea_attention
              ? UINT64_C(0)
              : layer_append
              ? UINT64_C(1)
              : checked_mul_u64(static_cast<uint64_t>(config_.kv_heads),
                                UINT64_C(2),
                                "adapter executes per append");
      const uint64_t adapter_append_calls_expected =
          fused_ea_attention ? UINT64_C(0)
                             : kv_append_stats_.htp_append_calls;
      const uint64_t expected_executes_htp = checked_mul_u64(
          adapter_append_calls_expected, append_executes_per_call,
          "expected adapter graph executes");
      if (adapter_calls != adapter_append_calls_expected ||
          adapter_executes != expected_executes_htp || adapter_staging != 0 ||
          adapter_rejected != 0 || adapter_sessions != 1) {
        fail("HTP KV append adapter counters do not match the executed schedule");
      }
      if (layer_append && !fused_ea_attention && adapter_calls != 0 &&
          (adapter_persistent_regs == 0 || adapter_transient_regs != 0)) {
        fail("HTP layer append requires persistent output slots and zero transient registrations");
      }
      uint64_t adapter_execute_ns = 0, adapter_input_copy_ns = 0;
      uint64_t adapter_append_total_ns = 0;
      tq_kv_append_htp_timings(&adapter_execute_ns, &adapter_input_copy_ns,
                               &adapter_append_total_ns);
      std::cout << "KV_APPEND_BACKEND_SUMMARY backend=htp"
                << " htp_append_calls=" << kv_append_stats_.htp_append_calls
                << " cpu_append_calls=" << kv_append_stats_.cpu_append_calls
                << " cpu_attention_calls=" << kv_append_stats_.cpu_attention_calls
                << " htp_attention_calls=" << kv_append_stats_.htp_attention_calls
                << " adapter_graph_executes=" << adapter_executes
                << " adapter_input_copies=" << adapter_input_copies
                << " adapter_input_copy_bytes=" << adapter_input_copy_bytes
                << " kv_output_staging_copies=" << adapter_staging
                << " adapter_sessions_created=" << adapter_sessions
                << " adapter_persistent_mem_registrations="
                << adapter_persistent_regs
                << " adapter_transient_mem_registrations="
                << adapter_transient_regs
                << " adapter_rejected_calls=" << adapter_rejected
                << " granularity="
                << (options_.decoder_execution_plan == "decoder-layer-separate-encode-attention" ? "integrated" :
                    fused_ea_attention ? "fused" :
                    layer_append ? "layer" : "head")
                << " executes_per_logical_call=" << append_executes_per_call
                << " host_fallback=0 pid=" << getpid() << '\n';
      std::cout << "KV_APPEND_BACKEND_TIMING backend=htp"
                << " execute_ns=" << adapter_execute_ns
                << " input_copy_ns=" << adapter_input_copy_ns
                << " append_total_ns=" << adapter_append_total_ns
                << " pid=" << getpid() << '\n';
#endif  // TQ_WITH_HTP_APPEND
    } else {
      if (kv_append_stats_.htp_append_calls != 0) {
        fail("CPU append backend unexpectedly executed HTP appends");
      }
      std::cout << "KV_APPEND_BACKEND_SUMMARY backend=cpu"
                << " htp_append_calls=0"
                << " cpu_append_calls=" << kv_append_stats_.cpu_append_calls
                << " cpu_attention_calls=" << kv_append_stats_.cpu_attention_calls
                << " htp_attention_calls=" << kv_append_stats_.htp_attention_calls
                << " adapter_graph_executes=0 adapter_input_copies=0"
                << " adapter_input_copy_bytes=0 kv_output_staging_copies=0"
                << " adapter_sessions_created=0"
                << " adapter_persistent_mem_registrations=0"
                << " adapter_transient_mem_registrations=0"
                << " adapter_rejected_calls=0"
                << " granularity=cpu executes_per_logical_call=0"
                << " host_fallback=0 pid=" << getpid() << '\n';
    }
    if (options_.attention_backend == "htp") {
#ifdef TQ_WITH_HTP_ATTENTION
      if (kv_append_stats_.cpu_attention_calls != 0) {
        fail("HTP attention backend fell back to the CPU kernel");
      }
      uint64_t adapter_calls = 0, adapter_executes = 0;
      uint64_t adapter_input_copies = 0, adapter_input_copy_bytes = 0;
      uint64_t adapter_output_copies = 0, adapter_output_copy_bytes = 0;
      uint64_t adapter_staging = 0, adapter_persistent_regs = 0;
      uint64_t adapter_transient_regs = 0, adapter_rejected = 0;
      uint64_t adapter_sessions = 0;
      tq_decode_attention_htp_counters(
          &adapter_calls, &adapter_executes, &adapter_input_copies,
          &adapter_input_copy_bytes, &adapter_output_copies,
          &adapter_output_copy_bytes, &adapter_staging,
          &adapter_persistent_regs, &adapter_transient_regs,
          &adapter_rejected);
      tq_decode_attention_htp_sessions(&adapter_sessions);
      const uint64_t attention_executes_per_call =
          decoder_layer_mode() ? UINT64_C(0) :
          head_attention ? static_cast<uint64_t>(config_.query_heads)
                         : UINT64_C(1);
      const uint64_t expected_attention_executes = checked_mul_u64(
          kv_append_stats_.htp_attention_calls, attention_executes_per_call,
          "expected attention graph executes");
      if (decoder_layer_mode()) {
        if (adapter_calls != 0 || adapter_executes != 0 || adapter_input_copies != 0 ||
            adapter_output_copies != 0 || adapter_input_copy_bytes != 0 ||
            adapter_output_copy_bytes != 0 || adapter_staging != 0 ||
            adapter_transient_regs != 0 || adapter_rejected != 0 || adapter_sessions != 1)
          fail("decoder-layer unexpectedly invoked standalone attention");
      } else if (adapter_calls != kv_append_stats_.htp_attention_calls ||
          adapter_executes != expected_attention_executes ||
          adapter_output_copies != kv_append_stats_.htp_attention_calls ||
          adapter_input_copies < kv_append_stats_.htp_attention_calls ||
          adapter_input_copy_bytes == 0 || adapter_output_copy_bytes == 0 ||
          adapter_staging != 0 || adapter_persistent_regs == 0 ||
          adapter_transient_regs != 0 || adapter_rejected != 0 ||
          adapter_sessions != 1) {
        fail("HTP attention adapter counters do not match the executed schedule");
      }
      uint64_t adapter_execute_ns = 0, adapter_input_copy_ns = 0;
      uint64_t adapter_transform_copy_ns = 0;
      uint64_t adapter_output_copy_ns = 0, adapter_total_ns = 0;
      uint64_t adapter_mem_register_ns = 0;
      tq_decode_attention_htp_timings(
          &adapter_execute_ns, &adapter_input_copy_ns,
          &adapter_transform_copy_ns, &adapter_output_copy_ns,
          &adapter_total_ns,
          &adapter_mem_register_ns);
      std::array<uint64_t, 9> profile{};
      tq_decode_attention_htp_profile(profile.data());
      if (profile[0] != 0) {
        uint64_t component_ticks = 0;
        for (size_t index = 2; index <= 7; ++index) {
          component_ticks = checked_add_u64(
              component_ticks, profile[index],
              "HTP attention DSP profile component ticks");
        }
        if (profile[0] != 1 || profile[1] == 0 || profile[8] == 0 ||
            profile[8] < component_ticks) {
          fail("HTP attention DSP profile is incomplete or inconsistent");
        }
      }
      std::cout << "ATTENTION_BACKEND_SUMMARY backend=htp"
                << " htp_attention_calls="
                << kv_append_stats_.htp_attention_calls
                << " cpu_attention_calls="
                << kv_append_stats_.cpu_attention_calls
                << " adapter_graph_executes=" << adapter_executes
                << " adapter_input_copies=" << adapter_input_copies
                << " adapter_input_copy_bytes=" << adapter_input_copy_bytes
                << " adapter_output_copies=" << adapter_output_copies
                << " adapter_output_copy_bytes=" << adapter_output_copy_bytes
                << " kv_output_staging_copies=" << adapter_staging
                << " adapter_sessions_created=" << adapter_sessions
                << " adapter_persistent_mem_registrations="
                << adapter_persistent_regs
                << " adapter_plane_reregistrations="
                << adapter_transient_regs
                << " adapter_rejected_calls=" << adapter_rejected
                << " granularity="
                << (options_.decoder_execution_plan == "decoder-layer-separate-encode-attention" ? "integrated" :
                    fused_ea_attention ? "fused" :
                    head_attention ? "head" : "layer")
                << " executes_per_logical_call="
                << attention_executes_per_call
                << " dispatch="
                << (decoder_layer_mode() ? "one_decoder_layer_graph" : fused_ea_attention
                        ? "one_layer_fused_encode_append_attention"
                        : head_attention ? "one_query_head"
                                         : "one_layer_all_heads")
                << " dense_kv_materialization_bytes=0"
                << " host_fallback=0 pid=" << getpid() << '\n';
      std::cout << "ATTENTION_NUMERICS backend=htp algorithm=packed-online"
                << " cpu_control_algorithm="
                << options_.cpu_attention_algorithm
                << " shadow_reference="
                << options_.attention_shadow_reference
                << " pid=" << getpid() << '\n';
      std::cout << "ATTENTION_BACKEND_TIMING backend=htp"
                << " execute_ns=" << adapter_execute_ns
                << " input_copy_ns=" << adapter_input_copy_ns
                << " transform_copy_ns=" << adapter_transform_copy_ns
                << " output_copy_ns=" << adapter_output_copy_ns
                << " mem_register_ns=" << adapter_mem_register_ns
                << " total_ns=" << adapter_total_ns
                << " pid=" << getpid() << '\n';
      std::cout << "PHASE4_ATTENTION_DSP_PROFILE backend=htp"
                << " collect_performance=" << (options_.performance ? 1 : 0)
                << " schema=" << profile[0]
                << " qtimer_hz=" << profile[1]
                << " packed_k_load_decode_ticks=" << profile[2]
                << " qk_ticks=" << profile[3]
                << " softmax_ticks=" << profile[4]
                << " packed_v_load_decode_ticks=" << profile[5]
                << " pv_ticks=" << profile[6]
                << " normalize_ticks=" << profile[7]
                << " total_ticks=" << profile[8]
                << " pid=" << getpid() << '\n';
      const uint32_t bucket_count =
          tq_decode_attention_htp_sequence_bucket_count();
      uint64_t bucket_calls_total = 0;
      for (uint32_t bucket_index = 0; bucket_index < bucket_count;
           ++bucket_index) {
        uint32_t sequence_length = 0;
        uint64_t bucket_calls = 0, bucket_execute_ns = 0;
        uint64_t bucket_total_ns = 0;
        std::array<uint64_t, 9> bucket_profile{};
        if (tq_decode_attention_htp_sequence_bucket(
                bucket_index, &sequence_length, &bucket_calls,
                &bucket_execute_ns, &bucket_total_ns,
                bucket_profile.data()) != TQ_STATUS_OK ||
            sequence_length == 0 || bucket_calls == 0) {
          fail("HTP attention sequence-length profile bucket is invalid");
        }
        bucket_calls_total = checked_add_u64(
            bucket_calls_total, bucket_calls,
            "HTP attention sequence-length profile calls");
        std::cout << "PHASE4_ATTENTION_SEQUENCE_BUCKET backend=htp"
                  << " sequence_length=" << sequence_length
                  << " calls=" << bucket_calls
                  << " execute_ns=" << bucket_execute_ns
                  << " total_ns=" << bucket_total_ns
                  << " schema=" << bucket_profile[0]
                  << " qtimer_hz=" << bucket_profile[1]
                  << " packed_k_load_decode_ticks=" << bucket_profile[2]
                  << " qk_ticks=" << bucket_profile[3]
                  << " softmax_ticks=" << bucket_profile[4]
                  << " packed_v_load_decode_ticks=" << bucket_profile[5]
                  << " pv_ticks=" << bucket_profile[6]
                  << " normalize_ticks=" << bucket_profile[7]
                  << " total_ticks=" << bucket_profile[8]
                  << " pid=" << getpid() << '\n';
      }
      if (bucket_calls_total != adapter_calls) {
        fail("HTP attention sequence-length buckets do not cover all calls");
      }
      for (const uint32_t requested : options_.attention_shadow_sequences) {
        if (!std::binary_search(attention_shadow_matched_sequences_.begin(),
                                attention_shadow_matched_sequences_.end(),
                                requested)) {
          fail("HTP attention CPU-shadow did not observe every requested "
               "sequence boundary");
        }
      }
      const bool automatic_shadow = automatic_attention_shadow_mode();
      const bool selected_shadow =
          !options_.attention_shadow_sequences.empty();
      const bool shadow_enabled = automatic_shadow || selected_shadow;
      if (attention_shadow_stats_.calls != attention_shadow_expected_calls_) {
        fail("HTP attention CPU-shadow coverage is incomplete");
      }
      std::cout << "ATTENTION_SHADOW_SUMMARY enabled="
                << (shadow_enabled ? 1 : 0)
                << " calls=" << attention_shadow_stats_.calls
                << " worst_relative_rms="
                << attention_shadow_stats_.worst_relative_rms
                << " minimum_cosine="
                << attention_shadow_stats_.minimum_cosine
                << " worst_normalized_max_abs="
                << attention_shadow_stats_.worst_normalized_max_abs
                << " worst_max_abs=" << attention_shadow_stats_.worst_max_abs
                << " max_relative_rms_gate=0.0002"
                << " min_cosine_gate=0.999999"
                << " max_normalized_max_abs_gate=0.00005"
                << " pid=" << getpid() << '\n';
      const char* shadow_mode =
          automatic_shadow && selected_shadow
              ? "auto_selected"
              : (automatic_shadow ? "auto"
                                  : (selected_shadow ? "selected"
                                                     : "disabled"));
      std::cout << "ATTENTION_SHADOW_COVERAGE mode=" << shadow_mode
                << " reference=" << options_.attention_shadow_reference
                << " requested_sequences="
                << format_u32_csv(options_.attention_shadow_sequences)
                << " matched_sequences="
                << format_u32_csv(attention_shadow_matched_sequences_)
                << " expected_calls=" << attention_shadow_expected_calls_
                << " actual_calls=" << attention_shadow_stats_.calls
                << " pid=" << getpid() << '\n';
#endif  // TQ_WITH_HTP_ATTENTION
    } else {
      if (kv_append_stats_.htp_attention_calls != 0) {
        fail("CPU attention backend unexpectedly executed HTP attention");
      }
      std::cout << "ATTENTION_BACKEND_SUMMARY backend=cpu"
                << " htp_attention_calls=0"
                << " cpu_attention_calls="
                << kv_append_stats_.cpu_attention_calls
                << " adapter_graph_executes=0 adapter_input_copies=0"
                << " adapter_input_copy_bytes=0 adapter_output_copies=0"
                << " adapter_output_copy_bytes=0 kv_output_staging_copies=0"
                << " adapter_sessions_created=0"
                << " adapter_persistent_mem_registrations=0"
                << " adapter_plane_reregistrations=0"
                << " adapter_rejected_calls=0"
                << " granularity=cpu executes_per_logical_call=0"
                << " dispatch=cpu_reference dense_kv_materialization_bytes=0"
                << " host_fallback=0 pid=" << getpid() << '\n';
      std::cout << "ATTENTION_NUMERICS backend=cpu algorithm="
                << options_.cpu_attention_algorithm
                << " cpu_control_algorithm="
                << options_.cpu_attention_algorithm
                << " shadow_reference=none pid=" << getpid() << '\n';
    }
#ifdef TQ_WITH_HTP_DECODER
    if (options_.decoder_backend == "htp") {
      TqDecoderResidentCounters counters{};
      tq_decoder_resident_htp_counters(&counters);
      if (config_.layers == 0 || appends_expected % config_.layers != 0) {
        fail("resident decoder call schedule is not layer-aligned");
      }
      const uint64_t steps = appends_expected / config_.layers;
      const uint64_t expected_glue_executes = checked_add_u64(
          checked_mul_u64(appends_expected, decoder_layer_mode() ? UINT64_C(0) : UINT64_C(8),
                          "resident decoder glue executes"),
          steps, "resident final RMSNorm executes");
      if (counters.sessions_created != 1 ||
          counters.workspaces_created != resident_workspaces_.size() ||
          counters.graph_executes != expected_glue_executes ||
          counters.persistent_mem_registrations == 0 ||
          counters.invocation_mem_registrations != 0 ||
          counters.host_hidden_loads != steps ||
          counters.host_intermediate_copies != 0 ||
          counters.cpu_elementwise_fallbacks != 0 ||
          counters.rejected_calls != 0 ||
          runtime.resident_execute_count() != expected_executes ||
          runtime.resident_registration_count() == 0) {
        fail("HTP resident decoder counters do not match the executed schedule");
      }
      if (decoder_layer_mode()) {
        TqDecoderLayerCounters integrated{};
        tq_decoder_layer_htp_counters(&integrated);
        const uint64_t slots = cache->buffer_descriptor().max_tokens / config_.chunk_size;
        const uint64_t per_layer_registrations = checked_mul_u64(
            config_.layers,
            checked_add_u64(UINT64_C(4),
                checked_mul_u64(UINT64_C(4) * config_.kv_heads, slots,
                                "decoder-layer output slot registrations"),
                "decoder-layer IO registrations"),
            "decoder-layer persistent registrations");
        const uint64_t expected_registrations = checked_add_u64(
            per_layer_registrations,
            checked_mul_u64(UINT64_C(6), (config_.layers + 3) / 4,
                            "decoder-layer shared IO registrations"),
            "decoder-layer total registrations");
        if (integrated.graph_executes != appends_expected ||
            integrated.contexts_loaded != (config_.layers + 3) / 4 ||
            integrated.persistent_mem_registrations != expected_registrations ||
            integrated.invocation_mem_registrations != 0 ||
            integrated.host_intermediate_copies != 0 || integrated.rejected_calls != 0)
          fail("decoder-layer counters differ from the executed schedule");
        std::cout << "DECODER_LAYER_SUMMARY graph_executes=" << integrated.graph_executes
                  << " execute_ns=" << integrated.graph_execute_ns
                  << " persistent_mem_registrations=" << integrated.persistent_mem_registrations
                  << " invocation_mem_registrations=0 host_fallback=0 pid=" << getpid() << '\n';
      }
      std::cout << "DECODER_BACKEND_SUMMARY backend=htp"
                << " sessions_created=" << counters.sessions_created
                << " workspaces_created=" << counters.workspaces_created
                << " graph_executes=" << counters.graph_executes
                << " linear_graph_executes="
                << runtime.resident_execute_count()
                << " persistent_mem_registrations="
                << counters.persistent_mem_registrations
                << " linear_mem_registrations="
                << runtime.resident_registration_count()
                << " invocation_mem_registrations="
                << counters.invocation_mem_registrations
                << " host_hidden_loads=" << counters.host_hidden_loads
                << " host_hidden_load_bytes="
                << counters.host_hidden_load_bytes
                << " host_intermediate_copies="
                << counters.host_intermediate_copies
                << " cpu_elementwise_fallbacks="
                << counters.cpu_elementwise_fallbacks
                << " rejected_calls=" << counters.rejected_calls
                << " hidden_allocation=rpcmem host_fallback=0 pid="
                << getpid() << '\n';
    } else
#endif
    {
      std::cout << "DECODER_BACKEND_SUMMARY backend=cpu"
                << " sessions_created=0 workspaces_created=0 graph_executes=0"
                << " linear_graph_executes=0 persistent_mem_registrations=0"
                << " linear_mem_registrations=0 invocation_mem_registrations=0"
                << " host_hidden_loads=0 host_hidden_load_bytes=0"
                << " host_intermediate_copies=0 cpu_elementwise_fallbacks=0"
                << " rejected_calls=0 hidden_allocation=host host_fallback=0 pid="
                << getpid() << '\n';
    }
    if (require_prior_reads &&
        (read_totals_.key_vectors == 0 || read_totals_.value_vectors == 0)) {
      fail("multi-step execution completed without reading prior KV cache vectors");
    }
    std::cout << "KV_CACHE_SUMMARY mode=" << cache->mode()
              << " token_mode=" << options_.token_mode << " layers=" << config_.layers
              << " tokens=" << final_tokens << " bytes=" << cache->bytes()
              << " prior_key_vectors=" << read_totals_.key_vectors
              << " prior_value_vectors=" << read_totals_.value_vectors
              << " prior_key_bytes=" << read_totals_.key_bytes
              << " prior_value_bytes=" << read_totals_.value_bytes
              << " path=" << cache_path_relative_ << " pid=" << getpid() << '\n';
    if (options_.performance) {
      const uint64_t logical_vector_bytes =
          static_cast<uint64_t>(cache->logical_vector_bytes());
      uint64_t active_payload_bytes = checked_mul_u64(
          static_cast<uint64_t>(config_.layers), static_cast<uint64_t>(config_.kv_heads),
          "active KV layer/head vectors");
      active_payload_bytes = checked_mul_u64(
          active_payload_bytes, static_cast<uint64_t>(final_tokens),
          "active KV token vectors");
      active_payload_bytes = checked_mul_u64(
          active_payload_bytes, UINT64_C(2), "active KV K/V vectors");
      active_payload_bytes = checked_mul_u64(
          active_payload_bytes, logical_vector_bytes, "active KV payload bytes");
      const uint64_t flush_ns = elapsed_ns(
          flush_started, flush_finished, "final KV flush");
      std::cout << "PHASE7_KV_MEMORY reserved_bytes=" << cache->bytes()
                << " active_payload_bytes=" << active_payload_bytes
                << " logical_vector_bytes=" << logical_vector_bytes
                << " tokens=" << final_tokens << " flush_ns=" << flush_ns
                << " pid=" << getpid() << '\n';
      std::cout << "PHASE7_TRANSFER_SCOPE qnn_internal=unobserved "
                   "hardware_traffic=unobserved pid="
                << getpid() << '\n';
      const uint64_t decode_tokens = static_cast<uint64_t>(decode_steps_);
      const uint64_t tpot_ns =
          decode_tokens == 0 ? 0 : decode_total_ns / decode_tokens;
      const uint64_t run_total_ns = checked_add_u64(
          ttft_ns, decode_total_ns, "Phase-7 inference total");
      std::cout << "PHASE7_RUN ttft_ns=" << ttft_ns
                << " decode_tokens=" << decode_tokens
                << " decode_total_ns=" << decode_total_ns
                << " tpot_ns=" << tpot_ns
                << " token_rate_tokens=" << decode_tokens
                << " token_rate_duration_ns=" << decode_total_ns
                << " total_ns=" << run_total_ns << " pid=" << getpid() << '\n';
    }
    log_memory("complete");
    if (config_.activation_transport_abi != kExpectedFp16ActivationTransportAbi) {
      const A16Saturation& saturation = runtime.saturation_stats();
      std::cout << "A16_SATURATION_SUMMARY calls=" << runtime.execute_count()
                << " input_low=" << saturation.input_low
                << " input_high=" << saturation.input_high
                << " output_low=" << saturation.output_low
                << " output_high=" << saturation.output_high
                << " pid=" << getpid() << '\n';
    }
    if (benchmark_replays_ != 0) {
      if (cache->backing() != KvBacking::kRpcmem)
        fail("benchmark replay must not reset a file-backed KV cache");
      benchmark_metrics->phase("sustained");
      const auto sustained_started = PerformanceClock::now();
      std::cout << "BENCH_SUSTAINED_BEGIN repeats=" << benchmark_replays_
                << " chunks=8 rows=128 context_reprepare=0 kv_reset=full_payload_and_sequence"
                << " baseline_outputs_preserved=1 pid=" << getpid() << '\n';
      for (size_t repeat = 0; repeat < benchmark_replays_; ++repeat) {
        const auto cycle_started = PerformanceClock::now();
        auto buffer = cache->buffer_descriptor();
        validate_tq_kv_buffer_descriptor(buffer);
        const auto reset_started = PerformanceClock::now();
        std::memset(static_cast<uint8_t*>(buffer.allocation_base) + kCacheHeaderBytes,
                    0, cache->bytes() - kCacheHeaderBytes);
        const uint64_t reset_ns = elapsed_ns(reset_started, PerformanceClock::now(), "replay reset");
        for (size_t layer = 0; layer < config_.layers; ++layer)
          if (cache->sequence(layer) != 0) fail("benchmark KV reset failed");
        sustained_active_ = true;
        uint64_t decoder_ns = 0;
        for (size_t chunk = 0; chunk < kChunkPplSteps; ++chunk) {
          const size_t position = chunk * config_.chunk_size;
          const auto begin = input_ids_.begin() + static_cast<std::ptrdiff_t>(position);
          const std::vector<int32_t> tokens(begin, begin + static_cast<std::ptrdiff_t>(config_.chunk_size));
          std::ostringstream capture;
          auto* original = std::cout.rdbuf(capture.rdbuf());
          try {
            const auto result = run_step(&runtime, cache.get(), "chunk_" + three_digits(chunk),
                                         tokens, position, prefill_graphs_, prefill_lm_);
            decoder_ns += result.duration_ns;
          } catch (...) { std::cout.rdbuf(original); throw; }
          std::cout.rdbuf(original);
          std::istringstream lines(capture.str());
          std::string line;
          while (std::getline(lines, line))
            std::cout << "BENCH_REPLAY_LOG iteration=" << repeat << ' ' << line << '\n';
        }
        sustained_active_ = false;
        for (size_t layer = 0; layer < config_.layers; ++layer)
          if (cache->sequence(layer) != config_.input_tokens)
            fail("benchmark replay has incomplete KV sequence");
        std::cout << "BENCH_SUSTAINED_CYCLE iteration=" << repeat
                  << " decoder_ns=" << decoder_ns << " reset_ns=" << reset_ns
                  << " reset_bytes=" << cache->bytes() - kCacheHeaderBytes
                  << " wall_ns=" << elapsed_ns(cycle_started, PerformanceClock::now(), "replay cycle")
                  << " context_reprepare=0 pid=" << getpid() << '\n';
      }
      std::cout << "BENCH_SUSTAINED_END repeats=" << benchmark_replays_
                << " wall_ns=" << elapsed_ns(sustained_started, PerformanceClock::now(), "sustained")
                << " pid=" << getpid() << '\n';
      benchmark_metrics->phase("post_sustained");
    }
    std::cout << "FULL_MODEL_OK pid=" << getpid() << '\n';
  }

 private:
  struct StepResult {
    std::vector<float> logits;
    int32_t argmax = 0;
    uint64_t duration_ns = 0;
    PerformanceTimePoint token_ready{};
    uint64_t graph_ns = 0, graph_calls = 0;
    std::array<uint64_t, 7> component_ns{};
  };

#ifdef TQ_WITH_HTP_DECODER
  void run_decode_benchmark(QnnRuntime* runtime, KvCacheStore* cache) {
    if (cache->backing() != KvBacking::kRpcmem) fail("decode benchmark requires rpcmem");
    const size_t requested = decode_steps_ + 1;
    const size_t warm_tokens = options_.warmup_generated_tokens == 0 ? requested
        : std::min(requested, options_.warmup_generated_tokens);
    if (options_.warmup_runs && warm_tokens < 2) fail("warmup must exercise prefill and decode");
    struct Record {
      size_t position = 0, rows = 0;
      int32_t input = -1, token = -1;
      uint64_t ready_ns = 0, graph_ns = 0, graph_calls = 0;
      tqbench::Cpu cpu{};
      tqbench::Io io{};
      std::array<uint64_t, 7> component_ns{};
      std::vector<float> logits;
    };
    std::cout << "AR_CONFIG prefill_tokens=" << config_.prefill_tokens
              << " generated_tokens=" << requested << " warmup_runs=" << options_.warmup_runs
              << " warmup_generated_tokens=" << warm_tokens
              << " measurement_runs=" << options_.measurement_runs
              << " ignore_eos=" << options_.benchmark_ignore_eos
              << " diagnostic_logits=" << options_.benchmark_logits
              << " plan=" << options_.decoder_execution_plan << " layers=" << config_.layers
              << " hidden_size=" << config_.hidden_size << " vocab_size=" << config_.vocab_size
              << " kv_heads=" << config_.kv_heads
              << " current_slot_registration=" << (tqmem::slot_registration_rolling ? "rolling" : "eager")
              << " capacity=" << cache->capacity() << " eos_ids=151643,151645"
              << " setup_ns=" << elapsed_ns(main_started_, PerformanceClock::now(), "AR setup")
              << " clock=steady_clock scope=token_ids_ready_to_token_selection pid=" << getpid() << '\n';
    const std::vector<int32_t> prompt(input_ids_.begin(),
        input_ids_.begin() + static_cast<std::ptrdiff_t>(config_.prefill_tokens));
    uint64_t steps = 0;
    uint64_t expected_slot_rebindings = 0;
    size_t last_registered_position = config_.prefill_tokens;
    for (size_t iteration = 0; iteration < options_.warmup_runs + options_.measurement_runs; ++iteration) {
      const bool warm = iteration < options_.warmup_runs;
      const size_t count = warm ? warm_tokens : requested;
      auto buffer = cache->buffer_descriptor();
      validate_tq_kv_buffer_descriptor(buffer);
      std::memset(static_cast<uint8_t*>(buffer.allocation_base) + kCacheHeaderBytes,
                  0, cache->bytes() - kCacheHeaderBytes);
      tq_kv_header(buffer)->generation = 0;
      std::vector<Record> records;
      records.reserve(count);
      if (benchmark_metrics) benchmark_metrics->phase(warm ? "ar_warmup_prefill" : "ar_prefill");
      // Flush BEFORE suppressing ostream: detailed QNN diagnostics use stderr.
      std::cout.flush();
      const auto saved = std::cout.rdstate();
      std::cout.setstate(std::ios::failbit);
      const auto cpu_start = tqbench::cpu();
      const auto io_start = tqbench::io();
      const auto start = PerformanceClock::now();
      try {
        StepResult previous = run_step(runtime, cache, "prefill", prompt, 0, prefill_graphs_, prefill_lm_);
        for (size_t index = 0;; ++index) {
          Record record;
          record.position = index == 0 ? 0 : config_.prefill_tokens + index - 1;
          record.rows = index == 0 ? config_.prefill_tokens : 1;
          record.input = index == 0 ? -1 : records.back().token;
          record.token = previous.argmax;
          record.ready_ns = elapsed_ns(start, previous.token_ready, "AR token ready");
          record.graph_ns = previous.graph_ns; record.graph_calls = previous.graph_calls;
          record.component_ns = previous.component_ns;
          record.cpu = tqbench::cpu(); record.io = tqbench::io();
          if (options_.benchmark_logits && !warm)
            record.logits.assign(previous.logits.end() - static_cast<std::ptrdiff_t>(config_.vocab_size), previous.logits.end());
          records.push_back(std::move(record));
          if (index + 1 == count || (!options_.benchmark_ignore_eos &&
              (previous.argmax == 151643 || previous.argmax == 151645))) break;
          if (index == 0 && benchmark_metrics) benchmark_metrics->phase(warm ? "ar_warmup_decode" : "ar_decode");
          previous = run_step(runtime, cache, "decode_" + three_digits(index), {previous.argmax},
              config_.prefill_tokens + index, decode_graphs_, decode_lm_);
        }
      } catch (...) { std::cout.clear(saved); throw; }
      std::cout.clear(saved);
      if (benchmark_metrics) benchmark_metrics->phase("ar_postrun");
      const size_t committed = config_.prefill_tokens + records.size() - 1;
      for (size_t layer = 0; layer < config_.layers; ++layer)
        if (cache->sequence(layer) != committed) fail("AR KV sequence mismatch");
      if (tq_kv_header(buffer)->generation != records.size() * config_.layers)
        fail("AR KV commit count mismatch");
      std::vector<int32_t> tokens;
      uint64_t last_ready = 0;
      auto cpu_before = cpu_start;
      auto io_before = io_start;
      const std::array<const char*, 7> names = {"projection", "mlp", "lm_head", "glue", "append", "attention", "integrated"};
      for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        const uint64_t calls = decoder_layer_mode() ? config_.layers + 2 : config_.layers * 17 + 2;
        if (r.graph_calls != calls || r.graph_ns > r.ready_ns - last_ready)
          fail("AR graph schedule/timing mismatch");
        std::cout << "AR_TOKEN iteration=" << iteration << " warmup=" << warm << " index=" << i
                  << " rows=" << r.rows << " position=" << r.position << " sequence_length=" << r.position + r.rows
                  << " input=" << r.input << " token=" << r.token << " ready_ns=" << r.ready_ns
                  << " interval_ns=" << r.ready_ns - last_ready << " graph_ns=" << r.graph_ns
                  << " graph_calls=" << r.graph_calls << " cpu_user_ns=" << r.cpu.user_ns - cpu_before.user_ns
                  << " cpu_system_ns=" << r.cpu.system_ns - cpu_before.system_ns
                  << " storage_read_bytes=" << r.io.read_bytes - io_before.read_bytes
                  << " minor_faults=" << r.io.minor_faults - io_before.minor_faults
                  << " major_faults=" << r.io.major_faults - io_before.major_faults
                  << " hidden_copy_bytes=" << r.rows * config_.hidden_size * sizeof(float)
                  << " logits_conversion_bytes=" << r.rows * config_.vocab_size * sizeof(float);
        for (size_t j = 0; j < names.size(); ++j) std::cout << ' ' << names[j] << "_ns=" << r.component_ns[j];
        std::cout << " pid=" << getpid() << '\n';
        last_ready = r.ready_ns; cpu_before = r.cpu; io_before = r.io; tokens.push_back(r.token);
        if (!r.logits.empty()) write_f32(output_dir_path_ + "/ar_" + three_digits(iteration) +
            "_token_" + three_digits(i) + "_logits.f32", r.logits);
      }
      write_i32(output_dir_path_ + "/ar_" + three_digits(iteration) + "_tokens.i32", tokens);
      if (!warm) cache->snapshot_to(output_dir_path_ + "/ar_" + three_digits(iteration) + "_kv.bin");
      std::cout << "AR_RUN iteration=" << iteration << " warmup=" << warm << " generated_tokens=" << records.size()
                << " decode_calls=" << records.size() - 1 << " ttft_ns=" << records.front().ready_ns
                << " decode_ns=" << records.back().ready_ns - records.front().ready_ns
                << " committed_tokens=" << committed << " generation=" << tq_kv_header(buffer)->generation
                << " context_reprepare=0 kv_reset=1 pid=" << getpid() << '\n';
      steps += records.size();
      if (tqmem::slot_registration_rolling) {
        for (size_t token = 1; token < records.size(); ++token) {
          if (records[token].position != last_registered_position)
            expected_slot_rebindings += config_.layers * config_.kv_heads * 4;
          last_registered_position = records[token].position;
        }
      }
    }
    TqDecoderResidentCounters counters{};
    tq_decoder_resident_htp_counters(&counters);
    if (counters.sessions_created != 1 || counters.workspaces_created != 2 ||
        counters.graph_executes != steps * (decoder_layer_mode() ? 1 : 8 * config_.layers + 1) ||
        runtime->resident_execute_count() != steps * (decoder_layer_mode() ? 1 : 7 * config_.layers + 1) ||
        counters.host_hidden_loads != steps || counters.host_intermediate_copies ||
        counters.cpu_elementwise_fallbacks || counters.invocation_mem_registrations || counters.rejected_calls ||
        kv_append_stats_.htp_append_calls != steps * config_.layers ||
        kv_append_stats_.htp_attention_calls != steps * config_.layers ||
        kv_append_stats_.cpu_append_calls || kv_append_stats_.cpu_attention_calls)
      fail("AR backend counters mismatch");
    TqDecoderLayerCounters integrated{};
    tq_decoder_layer_htp_counters(&integrated);
    const uint64_t expected_integrated = decoder_layer_mode() ? steps * config_.layers : 0;
    if (integrated.graph_executes != expected_integrated ||
        integrated.invocation_mem_registrations != expected_slot_rebindings ||
        integrated.host_intermediate_copies || integrated.rejected_calls)
      fail("AR integrated adapter counters mismatch");
    if (tqmem::slot_registration_rolling) {
      const uint64_t live = config_.layers * config_.kv_heads * 4;
      if (integrated.slot_live_handles != live || integrated.slot_peak_handles != live ||
          integrated.slot_registrations != live + expected_slot_rebindings ||
          integrated.slot_deregistrations != expected_slot_rebindings)
        fail("AR rolling slot registration counters mismatch");
    }
    uint64_t append_calls=0, append_executes=0, append_copies=0, append_bytes=0;
    uint64_t append_staging=0, append_persistent=0, append_transient=0, append_rejected=0;
    tq_kv_append_htp_counters(&append_calls, &append_executes, &append_copies, &append_bytes,
        &append_staging, &append_persistent, &append_transient, &append_rejected);
    uint64_t attention_calls=0, attention_executes=0, attention_copies=0, attention_bytes=0;
    uint64_t output_copies=0, output_bytes=0, attention_staging=0, attention_persistent=0;
    uint64_t attention_transient=0, attention_rejected=0;
    tq_decode_attention_htp_counters(&attention_calls, &attention_executes, &attention_copies,
        &attention_bytes, &output_copies, &output_bytes, &attention_staging,
        &attention_persistent, &attention_transient, &attention_rejected);
    const uint64_t standalone = decoder_layer_mode() ? 0 : steps * config_.layers;
    if (append_calls != standalone || append_executes != standalone || attention_calls != standalone ||
        attention_executes != standalone || append_staging || attention_staging ||
        append_transient || attention_transient || append_rejected || attention_rejected ||
        (decoder_layer_mode() && (append_copies || attention_copies || output_copies ||
                                 append_bytes || attention_bytes || output_bytes)))
      fail("AR standalone adapter counters mismatch");
    std::cout << "AR_RESOURCES scope=all_runs_including_warmup"
              << " integrated_executes=" << integrated.graph_executes
              << " integrated_registrations=" << integrated.persistent_mem_registrations
              << " integrated_registration_ns=" << integrated.mem_registration_ns
              << " append_executes=" << append_executes << " attention_executes=" << attention_executes
              << " glue_executes=" << counters.graph_executes
              << " linear_executes=" << runtime->resident_execute_count()
              << " hidden_copy_bytes=" << counters.host_hidden_load_bytes
              << " append_input_copy_bytes=" << append_bytes
              << " attention_input_copy_bytes=" << attention_bytes
              << " attention_output_copy_bytes=" << output_bytes
              << " invocation_registrations=" << integrated.invocation_mem_registrations
              << " slot_live_handles=" << integrated.slot_live_handles
              << " slot_peak_handles=" << integrated.slot_peak_handles
              << " slot_registrations=" << integrated.slot_registrations
              << " slot_deregistrations=" << integrated.slot_deregistrations
              << " slot_registration_ns=" << integrated.slot_registration_ns
              << " slot_deregistration_ns=" << integrated.slot_deregistration_ns
              << " intermediate_copies=0 staging_copies=0"
              << " pid=" << getpid() << '\n';
    std::cout << "AR_OK steps=" << steps << " htp_append_calls=" << kv_append_stats_.htp_append_calls
              << " htp_attention_calls=" << kv_append_stats_.htp_attention_calls
              << " cpu_append_calls=0 cpu_attention_calls=0 host_fallback=0 persistent_contexts=1"
              << " timing_file_writes=0 timing_logits_hashes=0 pid=" << getpid() << '\n';
    std::cout << "MEM_REGISTRATION mode=" << (tqmem::batched ? "batched" : "individual")
              << " batch_calls=" << tqmem::batch_calls << " batch_handles=" << tqmem::batch_handles
              << " scope=" << (tqmem::slot_registration_rolling ? "prepare_and_rolling_current_output_slots" : "prepare_current_output_slots")
              << " pid=" << getpid() << '\n';
    std::cout << "FULL_MODEL_OK pid=" << getpid() << '\n';
  }
#endif

  size_t benchmark_replays_ = 0;
  bool sustained_active_ = false;
  std::map<std::string, uint64_t> benchmark_logits_hashes_;

  bool chunk_ppl_mode() const {
    return config_.execution_profile == kChunkPplExecutionProfile;
  }

  bool decoder_layer_mode() const {
    return options_.decoder_execution_plan == "decoder-layer-separate-encode-attention" ||
           options_.decoder_execution_plan == "decoder-layer-fused-encode-attention";
  }

  bool chunk_canary_mode() const {
    return chunk_ppl_mode() && options_.chunk_limit_overridden;
  }

  bool automatic_attention_shadow_mode() const {
    return options_.dump_intermediates || chunk_canary_mode();
  }

  bool should_run_attention_shadow(uint32_t sequence_length) const {
    return automatic_attention_shadow_mode() ||
           std::binary_search(options_.attention_shadow_sequences.begin(),
                              options_.attention_shadow_sequences.end(),
                              sequence_length);
  }

  TqDecodeAttentionKernel attention_shadow_kernel() const {
    return options_.attention_shadow_reference == "packed-online"
               ? &tq_decode_attention_packed_online_cpu
               : &tq_decode_attention_cpu;
  }

  void record_attention_shadow_sequence(uint32_t sequence_length) {
    if (!std::binary_search(attention_shadow_matched_sequences_.begin(),
                            attention_shadow_matched_sequences_.end(),
                            sequence_length)) {
      attention_shadow_matched_sequences_.push_back(sequence_length);
      std::sort(attention_shadow_matched_sequences_.begin(),
                attention_shadow_matched_sequences_.end());
    }
  }

  std::unique_ptr<KvCacheStore> make_cache() const {
    if (config_.layers > std::numeric_limits<uint32_t>::max() ||
        config_.kv_heads > std::numeric_limits<uint32_t>::max() ||
        config_.head_dim > std::numeric_limits<uint32_t>::max()) {
      fail("model KV geometry exceeds the native ABI");
    }
    const auto layers = static_cast<uint32_t>(config_.layers);
    const auto heads = static_cast<uint32_t>(config_.kv_heads);
    const auto dimension = static_cast<uint32_t>(config_.head_dim);
    const std::array<uint8_t, 32> abi_id = parse_abi_id(config_.cache_abi_id);
    // Either HTP adapter requires one rpcmem/ION allocation whose complete KV
    // planes can be registered with QnnMem. --kv-store file remains a
    // deliberate negative control that either adapter must reject. Explicit
    // rpcmem also permits backing-controlled CPU/HTP comparisons.
    const bool htp_uses_kv = options_.kv_append_backend == "htp" ||
                             options_.attention_backend == "htp";
    KvBacking backing = htp_uses_kv ? KvBacking::kRpcmem : KvBacking::kFile;
    if (options_.kv_store == "file") backing = KvBacking::kFile;
    if (options_.kv_store == "rpcmem") backing = KvBacking::kRpcmem;
    if (options_.kv_mode == "fp16") {
      const size_t capacity =
          chunk_ppl_mode() ? config_.input_tokens
                           : config_.prefill_tokens + decode_steps_;
      if (capacity > std::numeric_limits<uint32_t>::max()) {
        fail("FP16 KV schedule exceeds the native ABI");
      }
      return std::make_unique<Fp16KvStore>(
          cache_path_, layers, heads, dimension, static_cast<uint32_t>(capacity),
          abi_id, backing);
    }
    const size_t active_tokens =
        chunk_ppl_mode() ? config_.input_tokens
                         : config_.prefill_tokens + decode_steps_;
    // CURRENT_PACKED stores one FP16 norm per token and aligns every head to
    // 64 bytes.  A QNN tensor memhandle cannot describe padding between heads,
    // so the active TQ4 capacity is rounded to 32 tokens (32 * 2 == 64).  The
    // committed sequence length remains the real schedule length.
    const uint64_t active_tq4_capacity =
        align_up_u64(static_cast<uint64_t>(active_tokens), 32,
                     "active TurboQuant KV capacity");
    const size_t tq4_capacity =
        options_.kv_capacity == "active"
            ? static_cast<size_t>(active_tq4_capacity)
            : config_.max_cache_tokens;
    if (tq4_capacity > std::numeric_limits<uint32_t>::max()) {
      fail("TurboQuant KV capacity exceeds the native ABI");
    }
    return std::make_unique<TurboQuantKvStore>(
        cache_path_, layers, heads, dimension,
        static_cast<uint32_t>(tq4_capacity), abi_id, backing);
  }

  void load_resident_assets() {
    const size_t embedding_elements =
        checked_product({config_.vocab_size, config_.hidden_size}, "embedding matrix");
    embedding_ = read_exact<uint16_t>(plan_.file("embedding.path"), embedding_elements);
    final_norm_ = read_exact<float>(plan_.file("final_norm.path"), config_.hidden_size);
    input_ids_ = read_i32_file(input_ids_path_);
    if (options_.input_ids.empty() &&
        input_ids_.size() != plan_.size_value("input_ids.count")) {
      fail("input_ids payload size differs from full_model.plan");
    }
    const size_t required =
        chunk_ppl_mode() ? config_.input_tokens
                         : config_.prefill_tokens + decode_steps_;
    if (options_.token_mode == "teacher" && input_ids_.size() != required) {
      fail("teacher token mode requires exactly prefill+decode input IDs");
    }
    if (options_.token_mode == "greedy" && input_ids_.size() < config_.prefill_tokens) {
      fail("greedy token mode requires at least the prefill prompt IDs");
    }
    for (const int32_t token : input_ids_) {
      if (token < 0 || static_cast<size_t>(token) >= config_.vocab_size) {
        fail("input_ids contains an out-of-vocabulary token");
      }
    }
    layer_constants_.reserve(config_.layers);
    prefill_graphs_.reserve(config_.layers);
    if (!chunk_ppl_mode()) decode_graphs_.reserve(config_.layers);
    for (size_t layer = 0; layer < config_.layers; ++layer) {
      layer_constants_.push_back(read_layer_constants(plan_, layer, config_));
      prefill_graphs_.push_back(read_layer_graphs(plan_, "prefill", layer, config_));
      if (!chunk_ppl_mode()) {
        decode_graphs_.push_back(read_layer_graphs(plan_, "decode", layer, config_));
      }
    }
    prefill_lm_ = read_graph_spec(plan_, "graph.prefill.lm_head");
    if (!chunk_ppl_mode()) {
      decode_lm_ = read_graph_spec(plan_, "graph.decode.lm_head");
    }
    const bool prefill_lm_valid =
        prefill_lm_.context < model_context_count(config_) &&
        prefill_lm_.input_rows == config_.prefill_tokens &&
        prefill_lm_.input_features == config_.hidden_size &&
        prefill_lm_.output_features == config_.vocab_size;
    const bool decode_lm_valid =
        chunk_ppl_mode() ||
        (decode_lm_.context < model_context_count(config_) &&
         decode_lm_.input_rows == 1 &&
         decode_lm_.input_features == config_.hidden_size &&
         decode_lm_.output_features == config_.vocab_size);
    if (!prefill_lm_valid || !decode_lm_valid) {
      fail("LM-head graph shape/context is inconsistent with the model");
    }
    const size_t context_count = plan_.size_value("context.count");
    const size_t expected_contexts = model_context_count(config_);
    if (context_count != expected_contexts) {
      fail("context.count must be " + std::to_string(expected_contexts));
    }
    resident_contexts_.reserve(context_count);
    for (size_t index = 0; index < context_count; ++index) {
      if (decoder_layer_mode() && index != prefill_lm_.context &&
          (chunk_ppl_mode() || index != decode_lm_.context)) continue;
      const std::string key = "context." + std::to_string(index) + ".path";
      resident_contexts_.emplace_back(plan_.file(key));
    }
    if (decoder_layer_mode()) {
      if (!chunk_ppl_mode() && prefill_lm_.context >= decode_lm_.context)
        fail("autoregressive LM contexts must be distinct and ordered prefill then decode");
      prefill_lm_.context = 0;
      if (!chunk_ppl_mode()) decode_lm_.context = 1;
    }
  }

  std::vector<const GraphSpec*> all_graph_specs() const {
    if (decoder_layer_mode()) return chunk_ppl_mode()
        ? std::vector<const GraphSpec*>{&prefill_lm_}
        : std::vector<const GraphSpec*>{&prefill_lm_, &decode_lm_};
    std::vector<const GraphSpec*> result;
    const size_t phases = chunk_ppl_mode() ? 1 : 2;
    result.reserve(config_.layers * kLinearsPerLayer * phases + phases);
    const auto append_layers = [&result](const std::vector<LayerGraphSpecs>& layers) {
      for (const LayerGraphSpecs& layer : layers) {
        result.insert(result.end(), {&layer.q, &layer.k, &layer.v, &layer.o,
                                     &layer.gate, &layer.up, &layer.down});
      }
    };
    append_layers(prefill_graphs_);
    if (!chunk_ppl_mode()) append_layers(decode_graphs_);
    result.push_back(&prefill_lm_);
    if (!chunk_ppl_mode()) result.push_back(&decode_lm_);
    return result;
  }

  std::vector<float> embedding_rows(const std::vector<int32_t>& tokens) const {
    const size_t rows = tokens.size();
    if (rows == 0) fail("embedding input cannot be empty");
    std::vector<float> result(checked_product({rows, config_.hidden_size}, "embedding output"));
    for (size_t row = 0; row < rows; ++row) {
      const int32_t token_id = tokens[row];
      if (token_id < 0 || static_cast<size_t>(token_id) >= config_.vocab_size) {
        fail("embedding input contains an out-of-vocabulary token");
      }
      const size_t token = static_cast<size_t>(token_id);
      const size_t source = token * config_.hidden_size;
      const size_t destination = row * config_.hidden_size;
      for (size_t channel = 0; channel < config_.hidden_size; ++channel) {
        result[destination + channel] = bfloat16_to_float(embedding_[source + channel]);
      }
    }
    return result;
  }

  int32_t last_row_argmax(const std::vector<float>& logits, size_t rows) const {
    const size_t expected = checked_product({rows, config_.vocab_size}, "logits");
    if (rows == 0 || logits.size() != expected || !all_finite(logits)) {
      fail("cannot select argmax from invalid logits");
    }
    const size_t base = (rows - 1) * config_.vocab_size;
    size_t best = 0;
    for (size_t token = 1; token < config_.vocab_size; ++token) {
      if (logits[base + token] > logits[base + best]) best = token;
    }
    if (best > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      fail("argmax token exceeds int32 range");
    }
    return static_cast<int32_t>(best);
  }

#ifdef TQ_WITH_HTP_DECODER
  StepResult run_step_resident(
      QnnRuntime* runtime, KvCacheStore* cache, const std::string& step,
      const std::vector<int32_t>& tokens, size_t position_start,
      const std::vector<LayerGraphSpecs>& graphs, const GraphSpec& lm_graph) {
    const size_t rows = tokens.size();
    if (rows == 0 || rows != lm_graph.input_rows ||
        rows > std::numeric_limits<uint32_t>::max() ||
        position_start > std::numeric_limits<uint32_t>::max()) {
      fail("resident decoder step has an invalid fixed-row schedule");
    }
    const auto found = resident_workspaces_.find(static_cast<uint32_t>(rows));
    if (found == resident_workspaces_.end()) {
      fail("resident decoder workspace was not prepared for this row shape");
    }
    const TqDecoderWorkspaceDescriptor& workspace = found->second;
    const uint32_t rows_u32 = static_cast<uint32_t>(rows);
    const uint32_t position_u32 = static_cast<uint32_t>(position_start);
    if (rows_u32 > std::numeric_limits<uint32_t>::max() - position_u32) {
      fail("resident decoder sequence length exceeds uint32");
    }
    const uint32_t sequence_length = position_u32 + rows_u32;
    const std::vector<float> embedding = embedding_rows(tokens);
    std::array<char, 512> decoder_error{};
    if (tq_decoder_resident_htp_load_hidden(
            rows_u32, embedding.data(), embedding.size(), decoder_error.data(),
            decoder_error.size()) != TQ_STATUS_OK) {
      fail("HTP resident hidden load failed: " +
           std::string(decoder_error.data()));
    }
    const uint64_t qnn_before = runtime->resident_execute_count();
    TqDecoderLayerCounters layer_before{};
    if (decoder_layer_mode()) tq_decoder_layer_htp_counters(&layer_before);
    struct QnnTimingSnapshot {
      QnnPerformance linear;
      TqDecoderResidentCounters glue{};
      TqDecoderLayerCounters integrated{};
      uint64_t glue_ns = 0;
      uint64_t append_ns = 0;
      uint64_t attention_ns = 0;
      uint64_t append_calls = 0;
      uint64_t attention_calls = 0;
    };
    auto qnn_timing_snapshot = [&]() {
      QnnTimingSnapshot snapshot;
      snapshot.linear = runtime->performance_stats();
      tq_decoder_resident_htp_counters(&snapshot.glue);
      tq_decoder_resident_htp_timings(&snapshot.glue_ns);
      tq_kv_append_htp_timings(&snapshot.append_ns, nullptr, nullptr);
      tq_kv_append_htp_counters(
          nullptr, &snapshot.append_calls, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr);
      tq_decode_attention_htp_timings(
          &snapshot.attention_ns, nullptr, nullptr, nullptr, nullptr, nullptr);
      tq_decode_attention_htp_counters(
          nullptr, &snapshot.attention_calls, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr);
      if (decoder_layer_mode())
        tq_decoder_layer_htp_counters(&snapshot.integrated);
      return snapshot;
    };
    const QnnTimingSnapshot timing_before = qnn_timing_snapshot();
    uint64_t cpu_shadow_ns = 0;
    const tqbench::Cpu cpu_before = benchmark_metrics ? tqbench::cpu() : tqbench::Cpu{};
    const PerformanceTimePoint step_started = PerformanceClock::now();
    auto dump_tensor = [&](size_t layer, const char* name,
                           const TqDecoderResidentTensor& tensor) {
      if (!options_.dump_intermediates || layer != 0) return;
      const std::string path = output_dir_path_ + "/" + step +
          "_layer_000_" + name + ".f32";
      if (tensor.data_type == TQ_DECODER_TENSOR_FLOAT16) {
        write_f32(path, runtime->recover_resident_fp16(tensor));
      } else {
        const auto* data = reinterpret_cast<const float*>(tensor.data);
        write_f32(path, std::vector<float>(data, data + tensor.element_count));
      }
    };
    for (size_t layer = 0; layer < config_.layers; ++layer) {
      const LayerConstants& constants = layer_constants_[layer];
      const LayerGraphSpecs& layer_graphs = graphs[layer];
      const uint32_t layer_u32 = static_cast<uint32_t>(layer);
      auto require_decoder = [&](uint32_t status, const char* operation) {
        if (status != TQ_STATUS_OK) {
          fail(std::string("HTP resident decoder ") + operation +
               " failed: " + decoder_error.data());
        }
      };
      dump_tensor(layer, "hidden_in", workspace.hidden_a);
      if (!decoder_layer_mode()) {
        decoder_error.fill('\0');
        require_decoder(tq_decoder_resident_htp_attention_norm(
                            rows_u32, layer_u32, decoder_error.data(),
                            decoder_error.size()),
                        "attention RMSNorm");
        runtime->execute_resident(layer_graphs.q, step, std::to_string(layer),
                                  "q_proj");
        runtime->execute_resident(layer_graphs.k, step, std::to_string(layer),
                                  "k_proj");
        runtime->execute_resident(layer_graphs.v, step, std::to_string(layer),
                                  "v_proj");
        decoder_error.fill('\0');
        require_decoder(tq_decoder_resident_htp_qkv_postprocess(
                            rows_u32, layer_u32, position_u32,
                            decoder_error.data(), decoder_error.size()),
                        "Q/K norm, RoPE and V conversion");
        dump_tensor(layer, "attention_norm", workspace.attention_norm);
        dump_tensor(layer, "q_projection", workspace.q_projection);
        dump_tensor(layer, "k_projection", workspace.k_projection);
        dump_tensor(layer, "v_projection", workspace.v_projection);
        dump_tensor(layer, "query", workspace.query);
      }

      const TqKvBufferDescriptor kv_buffer = cache->buffer_descriptor();
      validate_tq_kv_buffer_descriptor(kv_buffer);
      if (kv_buffer.allocation_identity != cache->inode() ||
          kv_buffer.allocation_bytes != cache->bytes()) {
        fail("resident decoder received a different KV allocation");
      }
      const TqTransformDescriptor key_transform =
          tq_transform_descriptor(constants.key_rotation, constants.codebook);
      const TqTransformDescriptor value_transform =
          tq_transform_descriptor(constants.value_rotation, constants.codebook);
      TqKvAppendMetrics append_metrics{};
      std::array<char, 512> append_error{};
      TqKvAppendInvocation append{};
      append.kv_buffer = &kv_buffer;
      append.k_new = TqConstTensorF32{
          reinterpret_cast<const float*>(workspace.key.data),
          workspace.key.element_count};
      append.v_new = TqConstTensorF32{
          reinterpret_cast<const float*>(workspace.value.data),
          workspace.value.element_count};
      append.k_transform = key_transform;
      append.v_transform = value_transform;
      append.layer = layer_u32;
      append.position = position_u32;
      append.rows = rows_u32;
      append.kv_heads = static_cast<uint32_t>(config_.kv_heads);
      append.head_dim = static_cast<uint32_t>(config_.head_dim);
      append.collect_performance = 0;
      append.metrics = &append_metrics;
      append.error_message = append_error.data();
      append.error_message_bytes = append_error.size();
      uint32_t append_status = options_.decoder_execution_plan == "layer-fused"
                                   ? TQ_STATUS_OK
                                   : TQ_STATUS_EXECUTION_ERROR;
      TqDecodeAttentionMetrics decode_metrics{};
      std::array<char, 512> attention_error{};
      TqDecodeAttentionInvocation attention{};
      attention.kv_buffer = &kv_buffer;
      attention.query = TqConstTensorF32{
          reinterpret_cast<const float*>(workspace.query.data),
          workspace.query.element_count};
      attention.context = TqMutableTensorF32{
          reinterpret_cast<float*>(workspace.attention_context.data),
          workspace.attention_context.element_count};
      attention.k_transform = key_transform;
      attention.v_transform = value_transform;
      attention.attention_mask = TqAttentionMaskDescriptor{
          TQ_ATTENTION_MASK_CAUSAL, position_u32, rows_u32, sequence_length};
      attention.layer = layer_u32;
      attention.query_heads = static_cast<uint32_t>(config_.query_heads);
      attention.kv_heads = static_cast<uint32_t>(config_.kv_heads);
      attention.head_dim = static_cast<uint32_t>(config_.head_dim);
      attention.collect_performance = 0;
      attention.metrics = &decode_metrics;
      attention.error_message = attention_error.data();
      attention.error_message_bytes = attention_error.size();
      uint32_t attention_status = TQ_STATUS_EXECUTION_ERROR;
      if (decoder_layer_mode()) {
        attention_status = tq_decoder_layer_htp_execute(
            rows_u32, layer_u32, position_u32, sequence_length,
            attention_error.data(), attention_error.size());
        ++kv_append_stats_.htp_append_calls;
        // Same analytic causal-read accounting used by the standalone HTP
        // adapter; this is a schedule count, not a hardware traffic counter.
        uint64_t prior = 0;
        if (tq_expected_prior_vector_reads(position_u32, rows_u32,
                static_cast<uint32_t>(config_.query_heads), &prior) != TQ_STATUS_OK)
          fail("decoder-layer causal schedule is invalid");
        decode_metrics.prior_key_vectors = prior;
        decode_metrics.prior_value_vectors = prior;
        std::cout << "HTP_GRAPH step=" << step << " layer=" << layer
                  << " op=decoder_layer graph=tq_decoder_layer_"
                  << (options_.decoder_execution_plan == "decoder-layer-separate-encode-attention" ? "split_" : "")
                  << "l"
                  << three_digits(layer) << "_r" << rows
                  << " resident=1 pid=" << getpid() << '\n';
      } else if (options_.decoder_execution_plan == "layer-fused") {
        attention_status = tq_encode_append_attention_htp(&append, &attention);
        ++kv_append_stats_.htp_append_calls;
      } else {
        append_status = tq_kv_append_htp(&append);
        ++kv_append_stats_.htp_append_calls;
        if (append_status != TQ_STATUS_OK) {
          fail("resident decoder HTP KV append failed: " +
               std::string(append_error.data()));
        }
        if (tq_kv_layer_metadata(kv_buffer)[layer].committed_tokens !=
            position_u32) {
          fail("resident decoder append modified committed metadata");
        }
        attention_status = tq_decode_attention_htp(&attention);
      }
      ++kv_append_stats_.htp_attention_calls;
      if (attention_status != TQ_STATUS_OK) {
        fail("resident decoder HTP Encode-Append/Attention failed: " +
             std::string(attention_error.data()) + " " +
             std::string(append_error.data()));
      }
      if (tq_kv_layer_metadata(kv_buffer)[layer].committed_tokens !=
          position_u32) {
        fail("resident decoder attention modified committed metadata");
      }

      if (should_run_attention_shadow(sequence_length)) {
        const PerformanceTimePoint shadow_started = PerformanceClock::now();
        ++attention_shadow_expected_calls_;
        record_attention_shadow_sequence(sequence_length);
        std::vector<float> shadow_context(
            static_cast<size_t>(workspace.attention_context.element_count), 0.0f);
        TqDecodeAttentionMetrics shadow_metrics{};
        std::array<char, 512> shadow_error{};
        TqDecodeAttentionInvocation shadow = attention;
        shadow.context = TqMutableTensorF32{shadow_context.data(),
                                            shadow_context.size()};
        shadow.metrics = &shadow_metrics;
        shadow.error_message = shadow_error.data();
        shadow.error_message_bytes = shadow_error.size();
        if (attention_shadow_kernel()(&shadow) != TQ_STATUS_OK) {
          fail("resident decoder attention shadow failed: " +
               std::string(shadow_error.data()));
        }
        const float* candidate_begin = reinterpret_cast<const float*>(
            workspace.attention_context.data);
        const std::vector<float> candidate(
            candidate_begin,
            candidate_begin + workspace.attention_context.element_count);
        const AttentionShadowMetrics metrics =
            compare_attention_contexts(shadow_context, candidate);
        ++attention_shadow_stats_.calls;
        attention_shadow_stats_.worst_relative_rms = std::max(
            attention_shadow_stats_.worst_relative_rms, metrics.relative_rms);
        attention_shadow_stats_.minimum_cosine = std::min(
            attention_shadow_stats_.minimum_cosine, metrics.cosine);
        attention_shadow_stats_.worst_normalized_max_abs = std::max(
            attention_shadow_stats_.worst_normalized_max_abs,
            metrics.normalized_max_abs);
        attention_shadow_stats_.worst_max_abs = std::max(
            attention_shadow_stats_.worst_max_abs, metrics.max_abs);
        std::cout << "ATTENTION_SHADOW step=" << step << " layer=" << layer
                  << " sequence_length=" << sequence_length
                  << " reference_algorithm="
                  << options_.attention_shadow_reference
                  << " relative_rms=" << metrics.relative_rms
                  << " cosine=" << metrics.cosine
                  << " normalized_max_abs=" << metrics.normalized_max_abs
                  << " max_abs=" << metrics.max_abs << " pid=" << getpid()
                  << '\n';
        if (metrics.relative_rms > kAttentionShadowMaxRelativeRms ||
            metrics.cosine < kAttentionShadowMinCosine ||
            metrics.normalized_max_abs >
                kAttentionShadowMaxNormalizedMaxAbs) {
          fail("resident HTP attention differs from its CPU shadow");
        }
        cpu_shadow_ns = checked_add_u64(
            cpu_shadow_ns,
            elapsed_ns(shadow_started, PerformanceClock::now(),
                       "resident CPU attention shadow"),
            "resident total CPU shadow time");
      }

      tq_commit_application_buffer(kv_buffer, layer, sequence_length,
                                   kv_durable_sync_);
      if (cache->sequence(layer) != sequence_length) {
        fail("resident decoder KV commit did not publish the sequence");
      }
      if (position_start != 0) {
        uint64_t expected_prior = 0;
        if (tq_expected_prior_vector_reads(
                position_u32, rows_u32,
                static_cast<uint32_t>(config_.query_heads),
                &expected_prior) != TQ_STATUS_OK ||
            decode_metrics.prior_key_vectors != expected_prior ||
            decode_metrics.prior_value_vectors != expected_prior) {
          fail("resident decoder prior-read evidence is inconsistent");
        }
        const uint64_t key_bytes = checked_mul_u64(
            decode_metrics.prior_key_vectors, cache->logical_vector_bytes(),
            "resident prior key bytes");
        const uint64_t value_bytes = checked_mul_u64(
            decode_metrics.prior_value_vectors, cache->logical_vector_bytes(),
            "resident prior value bytes");
        read_totals_.key_vectors = checked_add_u64(
            read_totals_.key_vectors, decode_metrics.prior_key_vectors,
            "resident total prior key reads");
        read_totals_.value_vectors = checked_add_u64(
            read_totals_.value_vectors, decode_metrics.prior_value_vectors,
            "resident total prior value reads");
        read_totals_.key_bytes = checked_add_u64(
            read_totals_.key_bytes, key_bytes, "resident prior key bytes");
        read_totals_.value_bytes = checked_add_u64(
            read_totals_.value_bytes, value_bytes, "resident prior value bytes");
        std::cout << "KV_PRIOR_READ step=" << step << " layer=" << layer
                  << " mode=" << cache->mode()
                  << " token_mode=" << options_.token_mode
                  << " prior_tokens=" << position_start
                  << " key_vectors=" << decode_metrics.prior_key_vectors
                  << " value_vectors=" << decode_metrics.prior_value_vectors
                  << " key_bytes=" << key_bytes << " value_bytes=" << value_bytes
                  << " key_checksum=" << decode_metrics.prior_key_checksum
                  << " value_checksum=" << decode_metrics.prior_value_checksum
                  << " pid=" << getpid() << '\n';
      }
      std::cout << "KV_LAYER_COMMIT step=" << step << " layer=" << layer
                << " before=" << position_start << " after=" << sequence_length
                << " pid=" << getpid() << '\n';
      if (options_.dump_intermediates) {
        const float* context_begin = reinterpret_cast<const float*>(
            workspace.attention_context.data);
        const std::vector<float> context(
            context_begin,
            context_begin + workspace.attention_context.element_count);
        const std::string path = output_dir_relative_ + "/" + step +
                                 "_layer_" + three_digits(layer) +
                                 "_attention_context.f32";
        write_f32(plan_.root() + "/" + path, context);
        std::cout << "ATTENTION_CONTEXT step=" << step << " layer=" << layer
                  << " rows=" << rows << " query_heads=" << config_.query_heads
                  << " head_dim=" << config_.head_dim << " finite=1 path="
                  << path << " mode=" << cache->mode()
                  << " attention_backend=htp pid=" << getpid() << '\n';
      }

      if (!decoder_layer_mode()) {
        decoder_error.fill('\0');
        require_decoder(tq_decoder_resident_htp_context_to_fp16(
                            rows_u32, decoder_error.data(), decoder_error.size()),
                        "attention context conversion");
        runtime->execute_resident(layer_graphs.o, step, std::to_string(layer),
                                  "o_proj");
        decoder_error.fill('\0');
        require_decoder(tq_decoder_resident_htp_attention_residual_norm(
                            rows_u32, layer_u32, decoder_error.data(),
                            decoder_error.size()),
                        "attention residual/RMSNorm");
        runtime->execute_resident(layer_graphs.gate, step, std::to_string(layer),
                                  "gate_proj");
        runtime->execute_resident(layer_graphs.up, step, std::to_string(layer),
                                  "up_proj");
        decoder_error.fill('\0');
        require_decoder(tq_decoder_resident_htp_silu_multiply(
                            rows_u32, decoder_error.data(), decoder_error.size()),
                        "SiLU multiply");
        runtime->execute_resident(layer_graphs.down, step, std::to_string(layer),
                                  "down_proj");
        decoder_error.fill('\0');
        require_decoder(tq_decoder_resident_htp_mlp_residual(
                            rows_u32, decoder_error.data(), decoder_error.size()),
                        "MLP residual");
        dump_tensor(layer, "attention_branch", workspace.attention_branch);
        dump_tensor(layer, "attention_residual", workspace.hidden_b);
        dump_tensor(layer, "mlp_norm", workspace.mlp_norm);
        dump_tensor(layer, "gate", workspace.gate);
        dump_tensor(layer, "up", workspace.up);
        dump_tensor(layer, "gated", workspace.gated);
        dump_tensor(layer, "down", workspace.down);
      }
      if (options_.dump_intermediates) {
        const float* hidden_begin =
            reinterpret_cast<const float*>(
                decoder_layer_mode() && (layer % 2 == 0)
                    ? workspace.hidden_b.data : workspace.hidden_a.data);
        const std::vector<float> hidden(
            hidden_begin, hidden_begin + workspace.hidden_a.element_count);
        if (!all_finite(hidden)) {
          fail("resident decoder produced a non-finite hidden state");
        }
        const std::string path = output_dir_relative_ + "/" + step +
                                 "_layer_" + three_digits(layer) +
                                 "_hidden.f32";
        write_f32(plan_.root() + "/" + path, hidden);
        std::cout << "LAYER_HIDDEN step=" << step << " layer=" << layer
                  << " rows=" << rows << " features=" << config_.hidden_size
                  << " finite=1 path=" << path << " mode=" << cache->mode()
                  << " token_mode=" << options_.token_mode
                  << " pid=" << getpid() << '\n';
      }
    }
    decoder_error.fill('\0');
    if (tq_decoder_resident_htp_final_norm(
            rows_u32, decoder_error.data(), decoder_error.size()) !=
        TQ_STATUS_OK) {
      fail("HTP resident final RMSNorm failed: " +
           std::string(decoder_error.data()));
    }
    runtime->execute_resident(lm_graph, step, "lm_head", "lm_head");
    const PerformanceTimePoint recover_started = PerformanceClock::now();
    std::vector<float> logits = runtime->recover_resident_fp16(workspace.logits);
    const int32_t argmax = last_row_argmax(logits, rows);
    const PerformanceTimePoint token_ready = PerformanceClock::now();
    const uint64_t logits_recover_ns = elapsed_ns(
        recover_started, PerformanceClock::now(), "resident logits recovery and argmax");
    const uint64_t expected_resident =
        decoder_layer_mode() ? UINT64_C(1) :
        checked_mul_u64(config_.layers, kLinearsPerLayer,
                        "resident decoder linear calls") + 1;
    if (runtime->resident_execute_count() - qnn_before != expected_resident) {
      fail("resident decoder linear graph count differs from the plan");
    }
    const uint64_t duration_ns = elapsed_ns(
        step_started, PerformanceClock::now(), "resident decoder step");
    const tqbench::Cpu cpu_after = benchmark_metrics ? tqbench::cpu() : tqbench::Cpu{};
    const QnnTimingSnapshot timing_after = qnn_timing_snapshot();
    const QnnPerformance linear_timing = performance_delta(
        timing_after.linear, timing_before.linear);
    // Every component is measured immediately around graphExecute, and these
    // calls are synchronous/non-overlapping. Fused EA belongs only to the
    // attention column; decoder-layer belongs only to integrated, so neither
    // is double-counted. LM head and final norm are included for EVERY plan.
    const std::array<const char*, 7> timing_names = {
        "projection", "mlp", "lm_head", "glue", "append", "attention", "integrated"};
    const std::array<uint64_t, 7> execute_times = {
        linear_timing.projection.execute_ns,
        linear_timing.mlp.execute_ns,
        linear_timing.lm_head.execute_ns,
        checked_difference_u64(timing_after.glue_ns, timing_before.glue_ns,
                               "resident glue execute time"),
        checked_difference_u64(timing_after.append_ns, timing_before.append_ns,
                               "resident append execute time"),
        checked_difference_u64(timing_after.attention_ns, timing_before.attention_ns,
                               "resident attention execute time"),
        checked_difference_u64(timing_after.integrated.graph_execute_ns,
                               timing_before.integrated.graph_execute_ns,
                               "resident integrated execute time")};
    const std::array<uint64_t, 7> execute_calls = {
        linear_timing.projection.calls,
        linear_timing.mlp.calls,
        linear_timing.lm_head.calls,
        checked_difference_u64(timing_after.glue.graph_executes,
                               timing_before.glue.graph_executes,
                               "resident glue execute count"),
        checked_difference_u64(timing_after.append_calls, timing_before.append_calls,
                               "resident append execute count"),
        checked_difference_u64(timing_after.attention_calls, timing_before.attention_calls,
                               "resident attention execute count"),
        checked_difference_u64(timing_after.integrated.graph_executes,
                               timing_before.integrated.graph_executes,
                               "resident integrated execute count")};
    const bool fused_ea =
        options_.decoder_execution_plan == "layer-fused" || decoder_layer_mode();
    const bool layer_append =
        options_.decoder_execution_plan.rfind("layer-", 0) == 0;
    const bool head_attention =
        options_.decoder_execution_plan == "head-head" ||
        options_.decoder_execution_plan == "layer-head";
    const std::array<uint64_t, 7> expected_execute_calls = {
        decoder_layer_mode() ? 0 : config_.layers * UINT64_C(4),
        decoder_layer_mode() ? 0 : config_.layers * UINT64_C(3),
        UINT64_C(1),
        decoder_layer_mode() ? UINT64_C(1) : config_.layers * UINT64_C(8) + 1,
        fused_ea ? 0 : config_.layers *
            (layer_append ? UINT64_C(1) : config_.kv_heads * UINT64_C(2)),
        decoder_layer_mode() ? 0 : config_.layers *
            (head_attention ? static_cast<uint64_t>(config_.query_heads) : UINT64_C(1)),
        decoder_layer_mode() ? static_cast<uint64_t>(config_.layers) : 0};
    uint64_t total_execute_ns = 0;
    uint64_t total_execute_calls = 0;
    for (size_t index = 0; index < timing_names.size(); ++index) {
      if (execute_calls[index] != expected_execute_calls[index])
        fail(std::string("resident QNN timing schedule mismatch: ") + timing_names[index]);
      if ((execute_calls[index] == 0) != (execute_times[index] == 0))
        fail(std::string("resident QNN timing/count mismatch: ") + timing_names[index]);
      total_execute_ns = checked_add_u64(
          total_execute_ns, execute_times[index], "resident total QNN execute time");
      total_execute_calls = checked_add_u64(
          total_execute_calls, execute_calls[index], "resident total QNN execute count");
    }
    const uint64_t outside_qnn_ns = checked_difference_u64(
        duration_ns, total_execute_ns, "resident step outside QNN execute");
    if (checked_add_u64(cpu_shadow_ns, logits_recover_ns,
                        "resident measured host work") > outside_qnn_ns)
      fail("resident host timers overlap QNN execute time");
    const std::string relative = output_dir_relative_ + "/" + step +
                                 "_logits.f32";
    if (!sustained_active_ && !options_.decode_benchmark) write_f32(plan_.root() + "/" + relative, logits);
    if (benchmark_metrics && !options_.decode_benchmark) {
      uint64_t digest = UINT64_C(14695981039346656037);
      const auto* data = reinterpret_cast<const uint8_t*>(logits.data());
      for (size_t i = 0; i < logits.size() * sizeof(float); ++i) {
        digest ^= data[i]; digest *= UINT64_C(1099511628211);
      }
      if (!sustained_active_) benchmark_logits_hashes_[step] = digest;
      else if (benchmark_logits_hashes_.at(step) != digest)
        fail("sustained replay logits hash differs from baseline");
      std::cout << "BENCH_CPU step=" << step << " user_ns=" << cpu_after.user_ns - cpu_before.user_ns
                << " system_ns=" << cpu_after.system_ns - cpu_before.system_ns
                << " scope=decoder_step pid=" << getpid() << '\n';
      std::cout << "BENCH_BOUNDARY_COPY step=" << step
                << " hidden_load_calls=1 hidden_load_bytes=" << embedding.size() * sizeof(float)
                << " logits_conversion_output_bytes=" << logits.size() * sizeof(float)
                << " logits_fnv1a64=" << digest << " replay=" << (sustained_active_ ? 1 : 0)
                << " pid=" << getpid() << '\n';
    }
    std::cout << "FULL_MODEL_LOGITS step=" << step << " rows=" << rows
              << " vocab=" << config_.vocab_size
              << " finite=1 path=" << relative << " pid=" << getpid() << '\n';
    std::cout << "CORRECTNESS_LOGITS step=" << step << " rows=" << rows
              << " vocab=" << config_.vocab_size << " finite=1 argmax="
              << argmax << " path=" << relative << " mode=" << cache->mode()
              << " token_mode=" << options_.token_mode << " pid=" << getpid()
              << '\n';
    std::cout << "TOKEN_PREDICTION step=" << step << " token=" << argmax
              << " mode=" << cache->mode()
              << " token_mode=" << options_.token_mode << " pid=" << getpid()
              << '\n';
    std::cout << "PHASE5_DECODER_STEP step=" << step << " rows=" << rows
              << " duration_ns=" << duration_ns
              << " linear_graph_executes=" << expected_resident
              << " decoder_glue_graph_executes="
              << (decoder_layer_mode() ? UINT64_C(1) : config_.layers * UINT64_C(8) + UINT64_C(1))
              << " hidden_host_roundtrips=0 cpu_elementwise_fallbacks=0 pid="
              << getpid() << '\n';
    std::cout << "DECODER_QNN_TIMING step=" << step << " rows=" << rows;
    for (size_t index = 0; index < timing_names.size(); ++index) {
      std::cout << ' ' << timing_names[index] << "_ns=" << execute_times[index]
                << ' ' << timing_names[index] << "_calls=" << execute_calls[index];
    }
    std::cout << " total_ns=" << total_execute_ns
              << " calls=" << total_execute_calls
              << " scope=full_step_including_final_norm_lm_head"
              << " timer=host_graph_execute_wall pid=" << getpid() << '\n';
    std::cout << "DECODER_HOST_TIMING step=" << step
              << " outside_qnn_ns=" << outside_qnn_ns
              << " cpu_shadow_ns=" << cpu_shadow_ns
              << " logits_recover_argmax_ns=" << logits_recover_ns
              << " diagnostic_dump_enabled=" << (options_.dump_intermediates ? 1 : 0)
              << " scope=within_decoder_step pid=" << getpid() << '\n';
    if (decoder_layer_mode()) {
      TqDecoderLayerCounters after{};
      tq_decoder_layer_htp_counters(&after);
      if (after.graph_executes - layer_before.graph_executes != config_.layers)
        fail("decoder-layer graph count differs from layer count");
      std::cout << "DECODER_LAYER_TIMING step=" << step
                << " graph_executes=" << after.graph_executes - layer_before.graph_executes
                << " execute_ns=" << after.graph_execute_ns - layer_before.graph_execute_ns
                << " scope=full_decoder_layer pid=" << getpid() << '\n';
    }
    return StepResult{std::move(logits), argmax, duration_ns, token_ready,
                      total_execute_ns, total_execute_calls, execute_times};
  }
#endif  // TQ_WITH_HTP_DECODER

  StepResult run_step(QnnRuntime* runtime, KvCacheStore* cache,
                      const std::string& step, const std::vector<int32_t>& tokens,
                      size_t position_start,
                      const std::vector<LayerGraphSpecs>& graphs,
    const GraphSpec& lm_graph) {
#ifdef TQ_WITH_HTP_DECODER
    if (options_.decoder_backend == "htp") {
      return run_step_resident(runtime, cache, step, tokens, position_start,
                               graphs, lm_graph);
    }
#endif
    const size_t rows = tokens.size();
    if (rows != lm_graph.input_rows) {
      fail("runtime step rows do not match its fixed QNN graph");
    }
    if (rows > std::numeric_limits<uint32_t>::max() ||
        position_start > std::numeric_limits<uint32_t>::max() ||
        config_.query_heads > std::numeric_limits<uint32_t>::max() ||
        config_.kv_heads > std::numeric_limits<uint32_t>::max() ||
        config_.head_dim > std::numeric_limits<uint32_t>::max()) {
      fail("runtime attention schedule exceeds the custom-op ABI");
    }
    const uint32_t rows_u32 = static_cast<uint32_t>(rows);
    const uint32_t position_u32 = static_cast<uint32_t>(position_start);
    if (rows_u32 > std::numeric_limits<uint32_t>::max() - position_u32) {
      fail("runtime attention sequence length exceeds uint32");
    }
    const uint32_t sequence_length = position_u32 + rows_u32;
    PerformanceTimePoint step_started{};
    QnnPerformance qnn_before;
    if (options_.performance) {
      step_started = PerformanceClock::now();
      qnn_before = runtime->performance_stats();
    }
    AttentionPerformance attention_total;
    std::vector<float> hidden = embedding_rows(tokens);
    for (size_t layer = 0; layer < config_.layers; ++layer) {
      const LayerConstants& constants = layer_constants_[layer];
      const LayerGraphSpecs& layer_graphs = graphs[layer];
      std::vector<float> normalized;
      rmsnorm(hidden, constants.input_norm, rows, config_.hidden_size,
              config_.rms_epsilon, &normalized);
      std::vector<float> query = runtime->execute(layer_graphs.q, normalized, step,
                                                  std::to_string(layer), "q_proj");
      std::vector<float> key = runtime->execute(layer_graphs.k, normalized, step,
                                                std::to_string(layer), "k_proj");
      std::vector<float> value = runtime->execute(layer_graphs.v, normalized, step,
                                                  std::to_string(layer), "v_proj");
      if (layer > std::numeric_limits<uint32_t>::max()) {
        fail("decoder layer exceeds the custom-op ABI");
      }
      const uint32_t layer_u32 = static_cast<uint32_t>(layer);
      const uint32_t query_heads_u32 =
          static_cast<uint32_t>(config_.query_heads);
      const uint32_t kv_heads_u32 =
          static_cast<uint32_t>(config_.kv_heads);
      const uint32_t head_dim_u32 =
          static_cast<uint32_t>(config_.head_dim);
      const TqKvBufferDescriptor kv_buffer = cache->buffer_descriptor();
      validate_tq_kv_buffer_descriptor(kv_buffer);
      if (kv_buffer.allocation_identity != cache->inode() ||
          kv_buffer.allocation_bytes != cache->bytes() ||
          std::string(tq_kv_mode(kv_buffer)) != cache->mode()) {
        fail("decoder layer received a different application KV allocation");
      }

      PerformanceTimePoint attention_started{};
      PerformanceTimePoint qk_started{};
      if (options_.performance) {
        attention_started = PerformanceClock::now();
        qk_started = attention_started;
      }
      head_norm_rope(&query, rows, config_.query_heads, config_.head_dim,
                     constants.q_norm, position_start, config_.rms_epsilon,
                     config_.rope_theta);
      head_norm_rope(&key, rows, config_.kv_heads, config_.head_dim,
                     constants.k_norm, position_start, config_.rms_epsilon,
                     config_.rope_theta);
      uint64_t qk_norm_rope_ns = 0;
      if (options_.performance) {
        qk_norm_rope_ns =
            elapsed_ns(qk_started, PerformanceClock::now(),
                       "attention QK norm/RoPE");
      }

      const TqTransformDescriptor key_transform =
          tq_transform_descriptor(constants.key_rotation, constants.codebook);
      const TqTransformDescriptor value_transform =
          tq_transform_descriptor(constants.value_rotation, constants.codebook);
      TqKvAppendMetrics append_metrics{};
      std::array<char, 512> append_error{};
      TqKvAppendInvocation append_invocation{};
      append_invocation.kv_buffer = &kv_buffer;
      append_invocation.k_new =
          TqConstTensorF32{key.data(), static_cast<uint64_t>(key.size())};
      append_invocation.v_new =
          TqConstTensorF32{value.data(), static_cast<uint64_t>(value.size())};
      append_invocation.k_transform = key_transform;
      append_invocation.v_transform = value_transform;
      append_invocation.layer = layer_u32;
      append_invocation.position = position_u32;
      append_invocation.rows = rows_u32;
      append_invocation.kv_heads = kv_heads_u32;
      append_invocation.head_dim = head_dim_u32;
      append_invocation.collect_performance =
          options_.performance ? UINT32_C(1) : UINT32_C(0);
      append_invocation.metrics = &append_metrics;
      append_invocation.error_message = append_error.data();
      append_invocation.error_message_bytes = append_error.size();
      uint32_t append_status = options_.decoder_execution_plan == "layer-fused"
                                   ? TQ_STATUS_OK
                                   : TQ_STATUS_EXECUTION_ERROR;
      if (options_.decoder_execution_plan == "layer-fused") {
        // The single fused call is issued after the matching attention
        // invocation has been assembled below.
      } else if (options_.kv_append_backend == "htp") {
#ifdef TQ_WITH_HTP_APPEND
        append_status = tq_kv_append_htp(&append_invocation);
        ++kv_append_stats_.htp_append_calls;
#else
        fail("HTP KV append requested from a build without the adapter");
#endif
      } else {
        append_status = kv_append_kernel_(&append_invocation);
        ++kv_append_stats_.cpu_append_calls;
      }
      if (append_status != TQ_STATUS_OK) {
        // Fail closed: no CPU fallback, no attention, no metadata commit.
        fail("TQ_KV_APPEND failed (backend=" + options_.kv_append_backend +
             "): " + std::string(append_error.data()));
      }
      if (tq_kv_layer_metadata(kv_buffer)[layer].committed_tokens !=
          position_u32) {
        fail("KV append kernel modified application-owned sequence metadata");
      }

      std::vector<float> context(query.size(), 0.0f);
      TqDecodeAttentionMetrics decode_metrics{};
      std::array<char, 512> attention_error{};
      TqDecodeAttentionInvocation attention_invocation{};
      attention_invocation.kv_buffer = &kv_buffer;
      attention_invocation.query =
          TqConstTensorF32{query.data(), static_cast<uint64_t>(query.size())};
      attention_invocation.context =
          TqMutableTensorF32{context.data(),
                             static_cast<uint64_t>(context.size())};
      attention_invocation.k_transform = key_transform;
      attention_invocation.v_transform = value_transform;
      attention_invocation.attention_mask =
          TqAttentionMaskDescriptor{TQ_ATTENTION_MASK_CAUSAL, position_u32,
                                    rows_u32, sequence_length};
      attention_invocation.layer = layer_u32;
      attention_invocation.query_heads = query_heads_u32;
      attention_invocation.kv_heads = kv_heads_u32;
      attention_invocation.head_dim = head_dim_u32;
      attention_invocation.collect_performance =
          options_.performance ? UINT32_C(1) : UINT32_C(0);
      attention_invocation.metrics = &decode_metrics;
      attention_invocation.error_message = attention_error.data();
      attention_invocation.error_message_bytes = attention_error.size();
      uint32_t attention_status = TQ_STATUS_EXECUTION_ERROR;
      if (options_.attention_backend == "htp") {
#ifdef TQ_WITH_HTP_ATTENTION
        if (options_.decoder_execution_plan == "layer-fused") {
          attention_status = tq_encode_append_attention_htp(
              &append_invocation, &attention_invocation);
          ++kv_append_stats_.htp_append_calls;
        } else {
          attention_status = tq_decode_attention_htp(&attention_invocation);
        }
        ++kv_append_stats_.htp_attention_calls;
#else
        fail("HTP attention requested from a build without the adapter");
#endif
      } else {
        attention_status = decode_attention_kernel_(&attention_invocation);
        ++kv_append_stats_.cpu_attention_calls;
      }
      if (attention_status != TQ_STATUS_OK) {
        // Fail closed: HTP attention never falls back to the CPU reference,
        // and the application-owned committed sequence is not advanced.
        fail("TQ_DECODE_ATTENTION failed (backend=" +
             options_.attention_backend + "): " +
             std::string(attention_error.data()));
      }
      if (tq_kv_layer_metadata(kv_buffer)[layer].committed_tokens !=
          position_u32) {
        fail("attention kernel modified application-owned sequence metadata");
      }

      // In correctness/dump runs, compare the HTP result with the production
      // CPU kernel on the exact same query, packed cache, transforms and mask.
      // This isolates attention implementation error from downstream TQ4
      // threshold discontinuities that can amplify a tiny earlier difference.
      if (options_.attention_backend == "htp" &&
          should_run_attention_shadow(sequence_length)) {
        ++attention_shadow_expected_calls_;
        record_attention_shadow_sequence(sequence_length);
        std::vector<float> shadow_context(context.size(), 0.0f);
        TqDecodeAttentionMetrics shadow_decode_metrics{};
        std::array<char, 512> shadow_error{};
        TqDecodeAttentionInvocation shadow_invocation = attention_invocation;
        shadow_invocation.context =
            TqMutableTensorF32{shadow_context.data(),
                               static_cast<uint64_t>(shadow_context.size())};
        shadow_invocation.collect_performance = 0;
        shadow_invocation.metrics = &shadow_decode_metrics;
        shadow_invocation.error_message = shadow_error.data();
        shadow_invocation.error_message_bytes = shadow_error.size();
        const uint32_t shadow_status =
            attention_shadow_kernel()(&shadow_invocation);
        if (shadow_status != TQ_STATUS_OK) {
          fail("CPU attention shadow failed: " +
               std::string(shadow_error.data()));
        }
        const AttentionShadowMetrics shadow =
            compare_attention_contexts(shadow_context, context);
        ++attention_shadow_stats_.calls;
        attention_shadow_stats_.worst_relative_rms = std::max(
            attention_shadow_stats_.worst_relative_rms,
            shadow.relative_rms);
        attention_shadow_stats_.minimum_cosine = std::min(
            attention_shadow_stats_.minimum_cosine, shadow.cosine);
        attention_shadow_stats_.worst_normalized_max_abs = std::max(
            attention_shadow_stats_.worst_normalized_max_abs,
            shadow.normalized_max_abs);
        attention_shadow_stats_.worst_max_abs = std::max(
            attention_shadow_stats_.worst_max_abs, shadow.max_abs);
        std::cout << "ATTENTION_SHADOW step=" << step
                  << " layer=" << layer
                  << " sequence_length=" << sequence_length
                  << " reference_algorithm="
                  << options_.attention_shadow_reference
                  << " relative_rms=" << shadow.relative_rms
                  << " cosine=" << shadow.cosine
                  << " normalized_max_abs=" << shadow.normalized_max_abs
                  << " max_abs=" << shadow.max_abs
                  << " pid=" << getpid() << '\n';
        if (shadow.relative_rms > kAttentionShadowMaxRelativeRms ||
            shadow.cosine < kAttentionShadowMinCosine ||
            shadow.normalized_max_abs >
                kAttentionShadowMaxNormalizedMaxAbs) {
          fail("HTP attention differs from the same-invocation CPU shadow");
        }
      }

      PerformanceTimePoint commit_started{};
      if (options_.performance) commit_started = PerformanceClock::now();
      tq_commit_application_buffer(kv_buffer, layer, sequence_length,
                                   kv_durable_sync_);
      uint64_t commit_ns = 0;
      PerformanceTimePoint attention_finished{};
      if (options_.performance) {
        attention_finished = PerformanceClock::now();
        commit_ns = elapsed_ns(commit_started, attention_finished,
                               "application KV commit");
      }
      if (cache->sequence(layer) != sequence_length) {
        fail("application KV commit did not publish the decoded sequence");
      }

      if (position_start != 0) {
        uint64_t expected_prior = 0;
        if (tq_expected_prior_vector_reads(
                position_u32, rows_u32, query_heads_u32,
                &expected_prior) != TQ_STATUS_OK) {
          fail("prior KV vector read count exceeds the custom-op ABI");
        }
        if (decode_metrics.prior_key_vectors != expected_prior ||
            decode_metrics.prior_value_vectors != expected_prior) {
          fail("custom attention prior-read evidence is inconsistent");
        }
        const uint64_t key_bytes = checked_mul_u64(
            decode_metrics.prior_key_vectors, cache->logical_vector_bytes(),
            "prior key payload bytes");
        const uint64_t value_bytes = checked_mul_u64(
            decode_metrics.prior_value_vectors, cache->logical_vector_bytes(),
            "prior value payload bytes");
        read_totals_.key_vectors = checked_add_u64(
            read_totals_.key_vectors, decode_metrics.prior_key_vectors,
            "total prior key reads");
        read_totals_.value_vectors = checked_add_u64(
            read_totals_.value_vectors, decode_metrics.prior_value_vectors,
            "total prior value reads");
        read_totals_.key_bytes = checked_add_u64(
            read_totals_.key_bytes, key_bytes, "total prior key payload bytes");
        read_totals_.value_bytes = checked_add_u64(
            read_totals_.value_bytes, value_bytes,
            "total prior value payload bytes");
        if (!options_.performance) {
          std::cout << "KV_PRIOR_READ step=" << step << " layer=" << layer
                    << " mode=" << cache->mode()
                    << " token_mode=" << options_.token_mode
                    << " prior_tokens=" << position_start
                    << " key_vectors=" << decode_metrics.prior_key_vectors
                    << " value_vectors=" << decode_metrics.prior_value_vectors
                    << " key_bytes=" << key_bytes
                    << " value_bytes=" << value_bytes
                    << " key_checksum=" << decode_metrics.prior_key_checksum
                    << " value_checksum=" << decode_metrics.prior_value_checksum
                    << " pid=" << getpid() << '\n';
        }
      }
      if (!options_.performance) {
        std::cout << "KV_LAYER_COMMIT step=" << step << " layer=" << layer
                  << " before=" << position_start
                  << " after=" << sequence_length << " pid=" << getpid()
                  << '\n';
      }
      if (!all_finite(context)) {
        fail("decode attention produced a non-finite context tensor");
      }
      if (options_.dump_intermediates) {
        const std::string context_relative =
            output_dir_relative_ + "/" + step + "_layer_" +
            three_digits(layer) + "_attention_context.f32";
        write_f32(plan_.root() + "/" + context_relative, context);
        std::cout << "ATTENTION_CONTEXT step=" << step
                  << " layer=" << layer << " rows=" << rows
                  << " query_heads=" << config_.query_heads
                  << " head_dim=" << config_.head_dim
                  << " finite=1 path=" << context_relative
                  << " mode=" << cache->mode()
                  << " attention_backend=" << options_.attention_backend
                  << " pid=" << getpid() << '\n';
      }

      AttentionPerformance attention;
      if (options_.performance) {
        attention.calls = 1;
        attention.qk_norm_rope_ns = qk_norm_rope_ns;
        attention.score_key_ns = decode_metrics.score_key_ns;
        attention.value_ns = decode_metrics.value_ns;
        attention.append_ns = append_metrics.append_ns;
        attention.commit_ns = commit_ns;
        attention.logical_read_bytes = decode_metrics.logical_read_bytes;
        attention.logical_append_bytes =
            append_metrics.logical_append_bytes;
        attention.total_ns = elapsed_ns(
            attention_started, attention_finished,
            "attention dispatched wall time");
        uint64_t component_total = checked_add_u64(
            attention.qk_norm_rope_ns, attention.score_key_ns,
            "attention component time");
        component_total = checked_add_u64(
            component_total, attention.value_ns, "attention component time");
        component_total = checked_add_u64(
            component_total, attention.append_ns, "attention component time");
        component_total = checked_add_u64(
            component_total, attention.commit_ns, "attention component time");
        if (attention.total_ns < component_total) {
          fail("attention wall time is smaller than its timed components");
        }
        add_attention_performance(&attention_total, attention);
      }
      std::vector<float> attention_output = runtime->execute(
          layer_graphs.o, context, step, std::to_string(layer), "o_proj");
      add_in_place(&hidden, attention_output);
      std::vector<float> mlp_input;
      rmsnorm(hidden, constants.post_norm, rows, config_.hidden_size,
              config_.rms_epsilon, &mlp_input);
      std::vector<float> gate = runtime->execute(layer_graphs.gate, mlp_input, step,
                                                 std::to_string(layer), "gate_proj");
      std::vector<float> up = runtime->execute(layer_graphs.up, mlp_input, step,
                                               std::to_string(layer), "up_proj");
      const std::vector<float> gated = silu_multiply(gate, up);
      const std::vector<float> down = runtime->execute(
          layer_graphs.down, gated, step, std::to_string(layer), "down_proj");
      add_in_place(&hidden, down);
      if (!all_finite(hidden)) fail("decoder layer produced a non-finite hidden state");
      if (options_.dump_intermediates) {
        const std::string relative = output_dir_relative_ + "/" + step +
                                     "_layer_" + three_digits(layer) + "_hidden.f32";
        write_f32(plan_.root() + "/" + relative, hidden);
        std::cout << "LAYER_HIDDEN step=" << step << " layer=" << layer
                  << " rows=" << rows << " features=" << config_.hidden_size
                  << " finite=1 path=" << relative << " mode=" << cache->mode()
                  << " token_mode=" << options_.token_mode << " pid=" << getpid()
                  << '\n';
      }
    }
    std::vector<float> normalized;
    rmsnorm(hidden, final_norm_, rows, config_.hidden_size, config_.rms_epsilon, &normalized);
    std::vector<float> logits = runtime->execute(
        lm_graph, normalized, step, "lm_head", "lm_head");
    if (!all_finite(logits)) fail("LM head produced non-finite logits");
    const int32_t argmax = last_row_argmax(logits, rows);
    uint64_t duration_ns = 0;
    if (options_.performance) {
      const PerformanceTimePoint step_finished = PerformanceClock::now();
      duration_ns = elapsed_ns(step_started, step_finished, "Phase-7 inference step");
      const QnnPerformance qnn = performance_delta(
          runtime->performance_stats(), qnn_before);
      const uint64_t expected_projection_calls = checked_mul_u64(
          static_cast<uint64_t>(config_.layers), UINT64_C(4),
          "Phase-7 projection calls");
      const uint64_t expected_mlp_calls = checked_mul_u64(
          static_cast<uint64_t>(config_.layers), UINT64_C(3),
          "Phase-7 MLP calls");
      if (qnn.projection.calls != expected_projection_calls ||
          qnn.mlp.calls != expected_mlp_calls || qnn.lm_head.calls != 1 ||
          attention_total.calls != static_cast<uint64_t>(config_.layers)) {
        fail("Phase-7 step aggregate call count differs from the decoder plan");
      }
      const bool cpu_attention = options_.attention_backend == "cpu";
      std::cout << "PHASE7_STEP step=" << step << " rows=" << rows
                << " duration_ns=" << duration_ns
                << " projection_calls=" << qnn.projection.calls
                << " projection_prepare_ns=" << qnn.projection.prepare_ns
                << " projection_execute_ns=" << qnn.projection.execute_ns
                << " projection_recover_ns=" << qnn.projection.recover_ns
                << " projection_native_input_bytes="
                << qnn.projection.native_input_bytes
                << " projection_native_output_bytes="
                << qnn.projection.native_output_bytes
                << " mlp_calls=" << qnn.mlp.calls
                << " mlp_prepare_ns=" << qnn.mlp.prepare_ns
                << " mlp_execute_ns=" << qnn.mlp.execute_ns
                << " mlp_recover_ns=" << qnn.mlp.recover_ns
                << " mlp_native_input_bytes=" << qnn.mlp.native_input_bytes
                << " mlp_native_output_bytes=" << qnn.mlp.native_output_bytes
                << " lm_head_calls=" << qnn.lm_head.calls
                << " lm_head_prepare_ns=" << qnn.lm_head.prepare_ns
                << " lm_head_execute_ns=" << qnn.lm_head.execute_ns
                << " lm_head_recover_ns=" << qnn.lm_head.recover_ns
                << " lm_head_native_input_bytes=" << qnn.lm_head.native_input_bytes
                << " lm_head_native_output_bytes=" << qnn.lm_head.native_output_bytes
                << " attention_backend=" << options_.attention_backend
                << " attention_calls=" << attention_total.calls
                << " attention_qk_norm_rope_ns="
                << attention_total.qk_norm_rope_ns
                << " attention_score_key_ns=" << attention_total.score_key_ns
                << " attention_value_ns=" << attention_total.value_ns
                << " attention_append_ns=" << attention_total.append_ns
                << " attention_commit_ns=" << attention_total.commit_ns
                << " attention_total_ns=" << attention_total.total_ns
                << " attention_logical_read_bytes="
                << attention_total.logical_read_bytes
                << " attention_logical_append_bytes="
                << attention_total.logical_append_bytes
                << " cpu_attention_calls="
                << (cpu_attention ? attention_total.calls : UINT64_C(0))
                << " cpu_attention_qk_norm_rope_ns="
                << (cpu_attention ? attention_total.qk_norm_rope_ns : UINT64_C(0))
                << " cpu_attention_score_key_ns="
                << (cpu_attention ? attention_total.score_key_ns : UINT64_C(0))
                << " cpu_attention_value_ns="
                << (cpu_attention ? attention_total.value_ns : UINT64_C(0))
                << " cpu_attention_append_ns="
                << (cpu_attention ? attention_total.append_ns : UINT64_C(0))
                << " cpu_attention_commit_ns="
                << (cpu_attention ? attention_total.commit_ns : UINT64_C(0))
                << " cpu_attention_total_ns="
                << (cpu_attention ? attention_total.total_ns : UINT64_C(0))
                << " cpu_attention_logical_read_bytes="
                << (cpu_attention ? attention_total.logical_read_bytes
                                  : UINT64_C(0))
                << " cpu_attention_logical_append_bytes="
                << (cpu_attention ? attention_total.logical_append_bytes
                                  : UINT64_C(0))
                << " pid=" << getpid() << '\n';
    }
    if (!options_.performance) {
      const std::string relative = output_dir_relative_ + "/" + step + "_logits.f32";
      write_f32(plan_.root() + "/" + relative, logits);
      std::cout << "FULL_MODEL_LOGITS step=" << step << " rows=" << rows
                << " vocab=" << config_.vocab_size << " finite=1 path=" << relative
                << " pid=" << getpid() << '\n';
      std::cout << "CORRECTNESS_LOGITS step=" << step << " rows=" << rows
                << " vocab=" << config_.vocab_size << " finite=1 argmax=" << argmax
                << " path=" << relative << " mode=" << cache->mode()
                << " token_mode=" << options_.token_mode << " pid=" << getpid() << '\n';
      std::cout << "TOKEN_PREDICTION step=" << step << " token=" << argmax
                << " mode=" << cache->mode() << " token_mode=" << options_.token_mode
                << " pid=" << getpid() << '\n';
    }
    return StepResult{std::move(logits), argmax, duration_ns};
  }

  PerformanceTimePoint main_started_;
  PerformanceTimePoint assets_resident_;
  Plan plan_;
  ModelConfig config_;
  std::string backend_path_;
  std::string system_path_;
  RunnerOptions options_;
  size_t decode_steps_ = 0;
  std::string input_ids_path_;
  std::string input_ids_relative_;
  std::string output_dir_path_;
  std::string output_dir_relative_;
  std::string cache_path_;
  std::string cache_path_relative_;
  std::vector<uint16_t> embedding_;
  std::vector<float> final_norm_;
  std::vector<int32_t> input_ids_;
  std::vector<LayerConstants> layer_constants_;
  std::vector<LayerGraphSpecs> prefill_graphs_;
  std::vector<LayerGraphSpecs> decode_graphs_;
  GraphSpec prefill_lm_;
  GraphSpec decode_lm_;
  std::vector<ResidentContext> resident_contexts_;
  CacheReadTotals read_totals_;
  TqKvAppendKernel kv_append_kernel_ = &tq_kv_append_cpu;
  TqDecodeAttentionKernel decode_attention_kernel_ =
      &tq_decode_attention_cpu;
  // Phase-3D/4 backend evidence. Checked fail-closed at the end of the run so
  // neither HTP operation can silently fall back to its CPU implementation.
  struct KvAppendBackendStats {
    uint64_t cpu_append_calls = 0;
    uint64_t htp_append_calls = 0;
    uint64_t cpu_attention_calls = 0;
    uint64_t htp_attention_calls = 0;
  };
  KvAppendBackendStats kv_append_stats_;
  struct AttentionShadowStats {
    uint64_t calls = 0;
    double worst_relative_rms = 0.0;
    double minimum_cosine = 1.0;
    double worst_normalized_max_abs = 0.0;
    double worst_max_abs = 0.0;
  };
  AttentionShadowStats attention_shadow_stats_;
  uint64_t attention_shadow_expected_calls_ = 0;
  std::vector<uint32_t> attention_shadow_matched_sequences_;
  bool kv_durable_sync_ = true;
#ifdef TQ_WITH_HTP_DECODER
  std::map<uint32_t, TqDecoderWorkspaceDescriptor> resident_workspaces_;
#endif
};

void usage() {
  std::cerr << "usage: turboquant_full_model --plan full_model.plan "
               "[--backend libQnnHtp.so] [--system libQnnSystem.so] "
               "[--kv-mode fp16|tq4-lm-wht] [--token-mode teacher|greedy] "
               "[--decode-steps N] [--chunk-size 128] [--chunk-limit 1] "
               "[--input-ids PATH] "
               "[--output-dir RELATIVE] "
               "[--cache-path RELATIVE] [--dump-intermediates 0|1] "
               "[--performance 0|1] [--kv-append-backend cpu|htp] "
               "[--kv-append-adapter-dir DIR] "
               "[--attention-backend cpu|htp] "
               "[--attention-adapter-dir DIR] "
               "[--decoder-execution-plan auto|head-head|head-layer|layer-head|layer-layer|"
               "decoder-layer-separate-encode-attention|decoder-layer-fused-encode-attention|"
               "layer-fused|encode-attention|decoder-layer|decoder-layer-split|decoder-layer-fused] "
               "[--decoder-backend cpu|htp] "
               "[--decoder-adapter-dir DIR] "
               "[--cpu-attention-algorithm two-pass|packed-online] "
               "[--attention-shadow-reference two-pass|packed-online] "
               "[--attention-shadow-sequences 128,256,...] "
               "[--kv-store auto|file|rpcmem] [--kv-capacity plan|active]\n";
}

}  // namespace

namespace {

void tq_write_abi_error(char* destination, uint64_t capacity,
                        const char* message) noexcept {
  if (destination == nullptr || capacity == 0) return;
  const uint64_t bounded_capacity = std::min(
      capacity,
      static_cast<uint64_t>(std::numeric_limits<size_t>::max()));
  const size_t bytes = static_cast<size_t>(bounded_capacity);
  const size_t message_bytes = std::strlen(message);
  const size_t copy_bytes = std::min(message_bytes, bytes - 1);
  std::memcpy(destination, message, copy_bytes);
  destination[copy_bytes] = '\0';
}

}  // namespace

extern "C" uint32_t tq_kv_layout_describe(
    const TqKvBufferDescriptor* buffer, TqKvLayoutDescriptor* layout,
    char* error_message, uint64_t error_message_bytes) {
  tq_write_abi_error(error_message, error_message_bytes, "");
  if (buffer == nullptr || layout == nullptr) {
    tq_write_abi_error(error_message, error_message_bytes,
                       "KV layout descriptor invocation is incomplete");
    return TQ_STATUS_INVALID_ARGUMENT;
  }
  try {
    const TqKvLayoutDescriptor result =
        tq_make_kv_layout_descriptor(*buffer);
    tq_store_versioned_descriptor(
        result, TQ_KV_LAYOUT_DESCRIPTOR_VERSION,
        TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES, layout, "KV layout descriptor");
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(error_message, error_message_bytes, error.what());
    return TQ_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    tq_write_abi_error(error_message, error_message_bytes,
                       "unknown KV layout descriptor failure");
    return TQ_STATUS_INVALID_ARGUMENT;
  }
}

extern "C" uint32_t tq_attention_execution_describe(
    const TqDecodeAttentionInvocation* invocation, uint32_t kv_tile_tokens,
    TqAttentionExecutionDescriptor* execution) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  tq_write_abi_error(invocation->error_message, invocation->error_message_bytes,
                     "");
  if (execution == nullptr) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "attention execution descriptor is null");
    return TQ_STATUS_INVALID_ARGUMENT;
  }
  try {
    const TqAttentionExecutionDescriptor result =
        tq_make_attention_execution_descriptor(*invocation, kv_tile_tokens);
    tq_store_versioned_descriptor(
        result, TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION,
        TQ_ATTENTION_EXECUTION_DESCRIPTOR_V1_BYTES, execution,
        "attention execution descriptor");
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes, error.what());
    return TQ_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "unknown attention execution descriptor failure");
    return TQ_STATUS_INVALID_ARGUMENT;
  }
}

extern "C" uint32_t tq_kv_append_cpu(
    const TqKvAppendInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  tq_write_abi_error(invocation->error_message, invocation->error_message_bytes,
                     "");
  try {
    tq_kv_append_cpu_impl(*invocation);
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "unknown CPU KV append failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Validation-only entry point shared with the HTP adapter. It performs exactly
// the checks tq_kv_append_cpu performs before writing (descriptor, geometry,
// element counts, committed position, capacity overflow, TQ4 transforms) and
// writes nothing. The HTP adapter calls this first so both backends enforce one
// contract; it returns INVALID_ARGUMENT so callers can distinguish a malformed
// invocation from an execution failure.
extern "C" uint32_t tq_kv_append_validate(
    const TqKvAppendInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  tq_write_abi_error(invocation->error_message, invocation->error_message_bytes,
                     "");
  try {
    tq_validate_kv_append_invocation(*invocation);
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes, error.what());
    return TQ_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "unknown KV append validation failure");
    return TQ_STATUS_INVALID_ARGUMENT;
  }
}

extern "C" uint32_t tq_decode_attention_cpu(
    const TqDecodeAttentionInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  tq_write_abi_error(invocation->error_message, invocation->error_message_bytes,
                     "");
  try {
    tq_decode_attention_cpu_impl(*invocation);
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "unknown CPU decode-attention failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

// Validation-only entry point shared with the HTP fused-attention adapter.
// It is the same single source used by both CPU attention implementations and
// performs no cache/context write, allowing the adapter to reject malformed
// calls before it dereferences transforms or registers any memory.
extern "C" uint32_t tq_decode_attention_validate(
    const TqDecodeAttentionInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  tq_write_abi_error(invocation->error_message, invocation->error_message_bytes,
                     "");
  try {
    (void)tq_validate_decode_attention_invocation(*invocation);
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes, error.what());
    return TQ_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "unknown decode-attention validation failure");
    return TQ_STATUS_INVALID_ARGUMENT;
  }
}

extern "C" uint32_t tq_decode_attention_packed_online_cpu(
    const TqDecodeAttentionInvocation* invocation) {
  if (invocation == nullptr) return TQ_STATUS_INVALID_ARGUMENT;
  tq_write_abi_error(invocation->error_message, invocation->error_message_bytes,
                     "");
  try {
    // Sixteen tokens is the initial Phase-4 tile contract.  It is deliberately
    // independent of sequence length and bounds temporary working storage.
    tq_decode_attention_packed_online_cpu_impl(*invocation, 16);
    return TQ_STATUS_OK;
  } catch (const std::exception& error) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes, error.what());
    return TQ_STATUS_EXECUTION_ERROR;
  } catch (...) {
    tq_write_abi_error(invocation->error_message,
                       invocation->error_message_bytes,
                       "unknown packed-online CPU attention failure");
    return TQ_STATUS_EXECUTION_ERROR;
  }
}

#ifdef TQ_KV_APPEND_TEST_SUPPORT
// Test-only factory: build a real FP16 KV cache via the production
// MappedFp16KvCache so header/geometry/validation are byte-identical to the
// deployed path (no re-implementation, no drift). The returned descriptor's
// allocation_base is the CPU-side buffer that tq_kv_append_cpu writes.
// These anonymous-namespace types are reachable here (same translation unit),
// exactly as tq_kv_append_cpu reaches tq_kv_append_cpu_impl.
extern "C" void* tq_test_make_fp16_cache(const char* path, uint32_t layers,
                                         uint32_t heads, uint32_t head_dim,
                                         uint32_t max_tokens, const char* abi_hex,
                                         TqKvBufferDescriptor* out_desc) {
  try {
    const std::array<uint8_t, 32> abi = parse_abi_id(abi_hex);
    auto* cache = new MappedFp16KvCache(path, layers, heads, head_dim, max_tokens, abi);
    *out_desc = cache->descriptor();
    return cache;
  } catch (...) {
    return nullptr;
  }
}

// Rpcmem-backed counterparts used by Phase-4 to prove that the exact
// production CURRENT_PACKED allocation/descriptor can be registered by QNN.
extern "C" void* tq_test_make_fp16_rpcmem_cache(
    uint32_t layers, uint32_t heads, uint32_t head_dim, uint32_t max_tokens,
    const char* abi_hex, TqKvBufferDescriptor* out_desc) {
  try {
    const std::array<uint8_t, 32> abi = parse_abi_id(abi_hex);
    auto* cache = new MappedFp16KvCache(
        "", layers, heads, head_dim, max_tokens, abi, KvBacking::kRpcmem);
    *out_desc = cache->descriptor();
    return cache;
  } catch (...) {
    return nullptr;
  }
}

// Set a layer's committed_tokens so tq_kv_append_cpu's position check passes.
extern "C" void tq_test_fp16_set_committed(const TqKvBufferDescriptor* desc,
                                           uint32_t layer, uint32_t tokens) {
  auto* st = reinterpret_cast<LayerState*>(
      desc->sequence_metadata + static_cast<uint64_t>(layer) * kLayerStateBytes);
  st->committed_tokens = tokens;
}

extern "C" void tq_test_fp16_free(void* handle) {
  delete reinterpret_cast<MappedFp16KvCache*>(handle);
}

// tq4-lm-wht counterpart: build a real TurboQuant4 KV cache via MappedKvCache
// (magic TQKVDV2, packed 4-bit indices + FP16 norm metadata). tq_test_fp16_set_committed
// works for this descriptor too (it writes the shared LayerState layout).
extern "C" void* tq_test_make_tq4_cache(const char* path, uint32_t layers,
                                        uint32_t heads, uint32_t head_dim,
                                        uint32_t max_tokens, const char* abi_hex,
                                        TqKvBufferDescriptor* out_desc) {
  try {
    const std::array<uint8_t, 32> abi = parse_abi_id(abi_hex);
    auto* cache = new MappedKvCache(path, layers, heads, head_dim, max_tokens, abi);
    *out_desc = cache->descriptor();
    return cache;
  } catch (...) {
    return nullptr;
  }
}

extern "C" void* tq_test_make_tq4_rpcmem_cache(
    uint32_t layers, uint32_t heads, uint32_t head_dim, uint32_t max_tokens,
    const char* abi_hex, TqKvBufferDescriptor* out_desc) {
  try {
    const std::array<uint8_t, 32> abi = parse_abi_id(abi_hex);
    auto* cache = new MappedKvCache(
        "", layers, heads, head_dim, max_tokens, abi, KvBacking::kRpcmem);
    *out_desc = cache->descriptor();
    return cache;
  } catch (...) {
    return nullptr;
  }
}

extern "C" void tq_test_tq4_free(void* handle) {
  delete reinterpret_cast<MappedKvCache*>(handle);
}
#endif  // TQ_KV_APPEND_TEST_SUPPORT

#ifndef TQ_KV_APPEND_NO_MAIN
int main(int argc, char** argv) {
  const PerformanceTimePoint main_started = PerformanceClock::now();
  try {
    const CliArgs args = parse_cli(argc, argv);
    if (const char* sample = std::getenv("TQ_BENCHMARK_SAMPLE_MS"))
      benchmark_metrics = std::make_unique<tqbench::Metrics>(
          parse_size_option(sample, "TQ_BENCHMARK_SAMPLE_MS"));
    const std::string plan_path = require_cli(args, "plan");
    const std::string root = parent_directory(plan_path);
    const std::string backend = args.count("backend") != 0
                                    ? args.at("backend")
                                    : root + "/libQnnHtp.so";
    const std::string system = args.count("system") != 0
                                   ? args.at("system")
                                   : root + "/libQnnSystem.so";
    const std::unordered_set<std::string> allowed = {
        "decode-benchmark", "benchmark-logits", "benchmark-ignore-eos", "warmup-runs",
        "warmup-generated-tokens", "measurement-runs",
        "graph-residency", "graph-retain-count", "graph-retain-contexts", "graph-retain-phase",
        "mem-registration",
        "current-slot-registration",
        "plan",          "backend",      "system",       "kv-mode",
        "token-mode",    "decode-steps", "chunk-size",   "chunk-limit",
        "input-ids",     "output-dir",
        "cache-path",    "dump-intermediates", "performance",
        "kv-append-backend", "kv-append-adapter-dir", "attention-backend",
        "attention-adapter-dir", "decoder-backend", "decoder-adapter-dir",
        "cpu-attention-algorithm",
        "attention-shadow-reference", "attention-shadow-sequences",
        "kv-store", "kv-capacity", "decoder-execution-plan"};
    for (const auto& argument : args) {
      if (allowed.find(argument.first) == allowed.end()) {
        fail("unknown CLI argument --" + argument.first);
      }
    }
    FullModelRunner runner(plan_path, backend, system, read_runner_options(args),
                           main_started);
    runner.run();
    if (benchmark_metrics) benchmark_metrics->finish();
    return 0;
  } catch (const std::exception& error) {
    usage();
    std::cerr << "turboquant_full_model: " << error.what() << '\n';
    return 1;
  }
}
#endif  // TQ_KV_APPEND_NO_MAIN
