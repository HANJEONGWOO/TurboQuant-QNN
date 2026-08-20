// Copyright (c) 2026.
//
// Historical Android/host CPU half of the Phase-2 one-decoder-layer vertical
// slice.  QNN's qnn-net-run executes every Linear on HTP; this executable
// performs the operations between those graphs on the application CPU:
// RMSNorm, Q/K head norms, RoPE, a packed tq4-lm-wht KV cache, causal GQA
// attention, residual adds, and the SiLU/gate product.
//
// qnn-net-run exposes dense float32 files at the process boundary even though
// the W8A16 graph's native QNN tensors are uFxp16.  K/V are consumed as a
// zero-transpose BSHD stride view and persisted in a fixed, 64-byte-aligned,
// MAP_SHARED cache.  The file bridge is still not the resident QNN/HTP
// zero-copy runtime planned for the next phase.

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::array<char, 8> kCacheMagic = {'T', 'Q', 'K', 'V', 'D', 'V', '2', '\0'};
constexpr uint32_t kCacheVersion = 2;
constexpr uint32_t kCacheHeaderBytes = 256;
constexpr uint32_t kLayerStateBytes = 64;
constexpr uint32_t kCacheAlignment = 64;
constexpr uint32_t kCacheFlags = 0x3;  // CPU-owned | MAP_SHARED
constexpr uint32_t kQnnUfixedPoint16 = 0x0416;
constexpr uint32_t kQnnFloat16 = 0x0216;
constexpr uint32_t kProjectionLayoutBshd = 1;
constexpr uint32_t kCacheLayoutLhtc = 2;

using Args = std::unordered_map<std::string, std::string>;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

size_t checked_mul_size(size_t left, size_t right, const std::string& what) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
    fail(what + " exceeds the addressable size range");
  }
  return left * right;
}

size_t checked_product(std::initializer_list<size_t> values, const std::string& what) {
  size_t result = 1;
  for (const size_t value : values) result = checked_mul_size(result, value, what);
  return result;
}

uint64_t checked_add_u64(uint64_t left, uint64_t right, const std::string& what) {
  if (right > std::numeric_limits<uint64_t>::max() - left) {
    fail(what + " exceeds the uint64 ABI range");
  }
  return left + right;
}

uint64_t checked_mul_u64(uint64_t left, uint64_t right, const std::string& what) {
  if (left != 0 && right > std::numeric_limits<uint64_t>::max() / left) {
    fail(what + " exceeds the uint64 ABI range");
  }
  return left * right;
}

uint64_t checked_align_up_u64(uint64_t value, uint64_t alignment,
                              const std::string& what) {
  if (alignment == 0 || (alignment & (alignment - 1u)) != 0) {
    fail("invalid alignment while calculating " + what);
  }
  return checked_add_u64(value, alignment - 1u, what) & ~(alignment - 1u);
}

Args parse_args(int argc, char** argv, int start) {
  Args result;
  for (int index = start; index < argc; index += 2) {
    const std::string key = argv[index];
    if (key.rfind("--", 0) != 0 || index + 1 >= argc) {
      fail("arguments must be --name value pairs; bad argument: " + key);
    }
    result.emplace(key.substr(2), argv[index + 1]);
  }
  return result;
}

const std::string& required(const Args& args, const std::string& name) {
  const auto found = args.find(name);
  if (found == args.end()) fail("missing --" + name);
  return found->second;
}

size_t size_arg(const Args& args, const std::string& name) {
  const auto& text = required(args, name);
  if (text.empty() || text.front() == '-') {
    fail("invalid non-negative integer for --" + name + ": " + text);
  }
  size_t consumed = 0;
  const auto value = std::stoull(text, &consumed);
  if (consumed != text.size()) fail("invalid integer for --" + name + ": " + text);
  if (value > std::numeric_limits<size_t>::max()) {
    fail("integer for --" + name + " exceeds the addressable size range");
  }
  return static_cast<size_t>(value);
}

float float_arg(const Args& args, const std::string& name) {
  const auto& text = required(args, name);
  size_t consumed = 0;
  const auto value = std::stof(text, &consumed);
  if (consumed != text.size()) fail("invalid float for --" + name + ": " + text);
  return value;
}

std::vector<float> read_f32(const std::string& path, size_t expected) {
  const size_t expected_bytes = checked_mul_size(expected, sizeof(float), path + " byte count");
  if (expected_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    fail(path + " is too large for the file interface");
  }
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) fail("cannot open " + path + ": " + std::strerror(errno));
  const auto bytes = stream.tellg();
  if (bytes < 0 || static_cast<uint64_t>(bytes) != expected_bytes) {
    fail(path + " has " + std::to_string(static_cast<long long>(bytes)) +
         " bytes; expected " + std::to_string(expected_bytes));
  }
  stream.seekg(0);
  std::vector<float> values(expected);
  stream.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes));
  if (!stream) fail("failed reading " + path);
  return values;
}

void write_f32(const std::string& path, const std::vector<float>& values) {
  const size_t bytes = checked_mul_size(values.size(), sizeof(float), path + " byte count");
  if (bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    fail(path + " is too large for the file interface");
  }
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) fail("cannot create " + path + ": " + std::strerror(errno));
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(bytes));
  if (!stream) fail("failed writing " + path);
}

uint16_t float_to_half(float value) {
  static_assert(sizeof(_Float16) == sizeof(uint16_t));
  const _Float16 half = static_cast<_Float16>(value);
  uint16_t bits = 0;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

float half_to_float(uint16_t value) {
  _Float16 half;
  std::memcpy(&half, &value, sizeof(value));
  return static_cast<float>(half);
}

void rmsnorm_rows(const std::vector<float>& input, const std::vector<float>& weight,
                  size_t rows, size_t dim, float eps, std::vector<float>* output) {
  const size_t elements = checked_product({rows, dim}, "RMSNorm tensor");
  if (input.size() != elements || weight.size() != dim) fail("RMSNorm shape mismatch");
  output->resize(input.size());
  for (size_t row = 0; row < rows; ++row) {
    float sum = 0.0f;
    const size_t base = row * dim;
    for (size_t channel = 0; channel < dim; ++channel) {
      const float value = input[base + channel];
      sum += value * value;
    }
    const float inverse = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
    for (size_t channel = 0; channel < dim; ++channel) {
      (*output)[base + channel] = input[base + channel] * inverse * weight[channel];
    }
  }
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
};

CacheGeometry cache_geometry(uint32_t layers, uint32_t heads, uint32_t head_dim,
                             uint32_t max_tokens) {
  const uint64_t packed_width = head_dim / 2u;
  CacheGeometry result{};
  result.layer_state_offset = kCacheHeaderBytes;
  result.index_head_stride = checked_align_up_u64(
      checked_mul_u64(max_tokens, packed_width, "index head stride"), kCacheAlignment,
      "index head stride");
  result.index_layer_stride =
      checked_mul_u64(heads, result.index_head_stride, "index layer stride");
  result.norm_head_stride = checked_align_up_u64(
      checked_mul_u64(max_tokens, sizeof(uint16_t), "norm head stride"), kCacheAlignment,
      "norm head stride");
  result.norm_layer_stride =
      checked_mul_u64(heads, result.norm_head_stride, "norm layer stride");
  result.key_indices_offset = checked_align_up_u64(
      checked_add_u64(result.layer_state_offset,
                      checked_mul_u64(layers, kLayerStateBytes, "layer state table"),
                      "key indices offset"),
      kCacheAlignment, "key indices offset");
  result.key_norms_offset = checked_align_up_u64(
      checked_add_u64(
          result.key_indices_offset,
          checked_mul_u64(layers, result.index_layer_stride, "key index planes"),
          "key norms offset"),
      kCacheAlignment, "key norms offset");
  result.value_indices_offset = checked_align_up_u64(
      checked_add_u64(
          result.key_norms_offset,
          checked_mul_u64(layers, result.norm_layer_stride, "key norm planes"),
          "value indices offset"),
      kCacheAlignment, "value indices offset");
  result.value_norms_offset = checked_align_up_u64(
      checked_add_u64(
          result.value_indices_offset,
          checked_mul_u64(layers, result.index_layer_stride, "value index planes"),
          "value norms offset"),
      kCacheAlignment, "value norms offset");
  result.total_bytes = checked_align_up_u64(
      checked_add_u64(
          result.value_norms_offset,
          checked_mul_u64(layers, result.norm_layer_stride, "value norm planes"),
          "cache allocation"),
      kCacheAlignment, "cache allocation");
  return result;
}

uint8_t hex_nibble(char value) {
  if (value >= '0' && value <= '9') return static_cast<uint8_t>(value - '0');
  if (value >= 'a' && value <= 'f') return static_cast<uint8_t>(value - 'a' + 10);
  if (value >= 'A' && value <= 'F') return static_cast<uint8_t>(value - 'A' + 10);
  fail("ABI id must contain exactly 64 hexadecimal characters");
}

std::array<uint8_t, 32> parse_abi_id(const std::string& text) {
  if (text.size() != 64) fail("ABI id must contain exactly 64 hexadecimal characters");
  std::array<uint8_t, 32> result{};
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<uint8_t>((hex_nibble(text[index * 2]) << 4) |
                                         hex_nibble(text[index * 2 + 1]));
  }
  return result;
}

int sync_mapping(void* address, size_t bytes, int flags) {
  int result = 0;
  do {
    result = msync(address, bytes, flags);
  } while (result != 0 && errno == EINTR);
  return result;
}

class MappedCache {
 public:
  MappedCache(const std::string& path, uint32_t layers, uint32_t heads, uint32_t head_dim,
              uint32_t max_tokens, const std::array<uint8_t, 32>& abi_id)
      : path_(path), expected_(cache_geometry(layers, heads, head_dim, max_tokens)) {
    const uint16_t endian_probe = 1;
    if (*reinterpret_cast<const uint8_t*>(&endian_probe) != 1) {
      fail("device KV ABI requires a little-endian CPU");
    }
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd_ < 0) fail("cannot open cache " + path + ": " + std::strerror(errno));
    try {
      int lock_result = 0;
      do {
        lock_result = flock(fd_, LOCK_EX);
      } while (lock_result != 0 && errno == EINTR);
      if (lock_result != 0) {
        fail("cannot lock cache " + path + ": " + std::strerror(errno));
      }
      locked_ = true;

      struct stat file_status {};
      if (fstat(fd_, &file_status) != 0) {
        fail("cannot stat cache " + path + ": " + std::strerror(errno));
      }
      if (file_status.st_size < 0) fail("cache has a negative file size: " + path);
      created_ = file_status.st_size == 0;
      if (created_) {
        if (expected_.total_bytes >
                static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
            expected_.total_bytes > std::numeric_limits<size_t>::max()) {
          fail("cache allocation is too large for this platform: " + path);
        }
        if (ftruncate(fd_, static_cast<off_t>(expected_.total_bytes)) != 0) {
          fail("cannot allocate fixed cache " + path + ": " + std::strerror(errno));
        }
        file_status.st_size = static_cast<off_t>(expected_.total_bytes);
      }
      if (file_status.st_size < static_cast<off_t>(kCacheHeaderBytes)) {
        fail("truncated device KV cache header in " + path);
      }
      const uint64_t file_bytes = static_cast<uint64_t>(file_status.st_size);
      if (file_bytes > std::numeric_limits<size_t>::max()) {
        fail("cache file is too large to mmap on this platform: " + path);
      }
      bytes_ = static_cast<size_t>(file_bytes);
      mapping_ = static_cast<uint8_t*>(
          mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
      if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        fail("cannot mmap cache " + path + ": " + std::strerror(errno));
      }
      inode_ = static_cast<uint64_t>(file_status.st_ino);
      if (reinterpret_cast<uintptr_t>(mapping_) % kCacheAlignment != 0) {
        fail("mmap base does not satisfy the 64-byte device KV alignment");
      }
      if (created_) initialize(layers, heads, head_dim, max_tokens, abi_id);
      validate(layers, heads, head_dim, max_tokens, abi_id);
    } catch (...) {
      release();
      throw;
    }
  }

  MappedCache(const MappedCache&) = delete;
  MappedCache& operator=(const MappedCache&) = delete;

  ~MappedCache() { release(); }

  bool created() const { return created_; }
  uint64_t inode() const { return inode_; }
  size_t bytes() const { return bytes_; }
  uint32_t max_tokens() const { return header()->max_tokens; }
  uint32_t head_dim() const { return header()->head_dim; }
  uint32_t num_kv_heads() const { return header()->num_kv_heads; }
  uint32_t sequence(size_t layer) const { return state(layer)->committed_tokens; }
  uint64_t generation(size_t layer) const { return state(layer)->generation; }
  uint32_t packed_width() const { return header()->packed_width; }

  const uint8_t* index(bool key, size_t layer, size_t head, size_t token) const {
    const uint64_t plane = key ? header()->key_indices_offset : header()->value_indices_offset;
    return mapping_ + plane + layer * header()->index_layer_stride +
           head * header()->index_head_stride + token * header()->packed_width;
  }

  uint8_t* mutable_index(bool key, size_t layer, size_t head, size_t token) {
    return const_cast<uint8_t*>(
        static_cast<const MappedCache*>(this)->index(key, layer, head, token));
  }

  uint16_t norm(bool key, size_t layer, size_t head, size_t token) const {
    const uint64_t plane = key ? header()->key_norms_offset : header()->value_norms_offset;
    const uint64_t offset = plane + layer * header()->norm_layer_stride +
                            head * header()->norm_head_stride + token * sizeof(uint16_t);
    uint16_t value = 0;
    std::memcpy(&value, mapping_ + offset, sizeof(value));
    return value;
  }

  void set_norm(bool key, size_t layer, size_t head, size_t token, uint16_t value) {
    const uint64_t plane = key ? header()->key_norms_offset : header()->value_norms_offset;
    const uint64_t offset = plane + layer * header()->norm_layer_stride +
                            head * header()->norm_head_stride + token * sizeof(uint16_t);
    std::memcpy(mapping_ + offset, &value, sizeof(value));
  }

  void commit(size_t layer, uint32_t sequence) {
    LayerState* const layer_state = state(layer);
    if (sequence > header()->max_tokens) fail("cannot commit beyond the cache capacity");

    // Keep the old metadata authoritative until every dirty payload page is durable.
    if (sync_mapping(mapping_, bytes_, MS_SYNC) != 0) {
      fail("failed to persist device KV payload: " + std::string(std::strerror(errno)));
    }

    const uint64_t old_header_generation = header()->generation;
    const uint64_t old_layer_generation = layer_state->generation;
    const uint32_t old_committed_tokens = layer_state->committed_tokens;
    const uint64_t next_generation =
        checked_add_u64(old_header_generation, 1u, "cache generation");
    header()->generation = next_generation;
    layer_state->generation = next_generation;
    layer_state->committed_tokens = sequence;

    const size_t metadata_bytes = static_cast<size_t>(expected_.key_indices_offset);
    if (sync_mapping(mapping_, metadata_bytes, MS_SYNC) != 0) {
      const int commit_error = errno;
      header()->generation = old_header_generation;
      layer_state->generation = old_layer_generation;
      layer_state->committed_tokens = old_committed_tokens;
      const int rollback_result = sync_mapping(mapping_, metadata_bytes, MS_SYNC);
      const int rollback_error = errno;
      std::string message =
          "failed to commit device KV metadata: " + std::string(std::strerror(commit_error));
      if (rollback_result != 0) {
        message += "; metadata rollback also failed: ";
        message += std::strerror(rollback_error);
      }
      fail(message);
    }
  }

 private:
  CacheHeader* header() { return reinterpret_cast<CacheHeader*>(mapping_); }
  const CacheHeader* header() const { return reinterpret_cast<const CacheHeader*>(mapping_); }
  LayerState* state(size_t layer) {
    if (layer >= header()->num_layers) fail("cache layer is outside the fixed allocation");
    return reinterpret_cast<LayerState*>(mapping_ + header()->layer_state_offset) + layer;
  }
  const LayerState* state(size_t layer) const {
    return const_cast<MappedCache*>(this)->state(layer);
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
    value.packed_width = head_dim / 2u;
    value.projection_dtype = kQnnUfixedPoint16;
    value.norm_dtype = kQnnFloat16;
    value.index_bits = 4;
    value.projection_layout = kProjectionLayoutBshd;
    value.cache_layout = kCacheLayoutLhtc;
    value.layer_state_offset = expected_.layer_state_offset;
    value.key_indices_offset = expected_.key_indices_offset;
    value.key_norms_offset = expected_.key_norms_offset;
    value.value_indices_offset = expected_.value_indices_offset;
    value.value_norms_offset = expected_.value_norms_offset;
    value.index_head_stride = expected_.index_head_stride;
    value.index_layer_stride = expected_.index_layer_stride;
    value.norm_head_stride = expected_.norm_head_stride;
    value.norm_layer_stride = expected_.norm_layer_stride;
    value.total_bytes = expected_.total_bytes;
    std::memcpy(value.abi_id, abi_id.data(), abi_id.size());
    std::memcpy(mapping_, &value, sizeof(value));
    const size_t metadata_bytes = static_cast<size_t>(expected_.key_indices_offset);
    if (sync_mapping(mapping_, metadata_bytes, MS_SYNC) != 0) {
      fail("failed to initialize device KV metadata: " + std::string(std::strerror(errno)));
    }
  }

  void release() noexcept {
    if (mapping_ != nullptr) {
      munmap(mapping_, bytes_);
      mapping_ = nullptr;
    }
    if (fd_ >= 0) {
      if (locked_) flock(fd_, LOCK_UN);
      close(fd_);
      fd_ = -1;
      locked_ = false;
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
        value.packed_width != head_dim / 2u || value.projection_dtype != kQnnUfixedPoint16 ||
        value.norm_dtype != kQnnFloat16 || value.index_bits != 4 ||
        value.projection_layout != kProjectionLayoutBshd ||
        value.cache_layout != kCacheLayoutLhtc || value.total_bytes != bytes_ ||
        std::memcmp(value.abi_id, abi_id.data(), abi_id.size()) != 0) {
      fail("device KV cache metadata/ABI id does not match this run");
    }
    if (value.layer_state_offset != expected_.layer_state_offset ||
        value.key_indices_offset != expected_.key_indices_offset ||
        value.key_norms_offset != expected_.key_norms_offset ||
        value.value_indices_offset != expected_.value_indices_offset ||
        value.value_norms_offset != expected_.value_norms_offset ||
        value.index_head_stride != expected_.index_head_stride ||
        value.index_layer_stride != expected_.index_layer_stride ||
        value.norm_head_stride != expected_.norm_head_stride ||
        value.norm_layer_stride != expected_.norm_layer_stride) {
      fail("device KV cache offset/stride table is invalid");
    }
    for (uint64_t offset : {value.layer_state_offset, value.key_indices_offset,
                            value.key_norms_offset, value.value_indices_offset,
                            value.value_norms_offset, value.total_bytes}) {
      if (offset % kCacheAlignment != 0) fail("device KV region is not 64-byte aligned");
    }
    for (size_t layer = 0; layer < value.num_layers; ++layer) {
      if (state(layer)->committed_tokens > value.max_tokens ||
          state(layer)->generation > value.generation) {
        fail("device KV layer state is corrupt");
      }
    }
  }

  std::string path_;
  CacheGeometry expected_{};
  int fd_ = -1;
  uint8_t* mapping_ = nullptr;
  size_t bytes_ = 0;
  uint64_t inode_ = 0;
  bool created_ = false;
  bool locked_ = false;
};

std::vector<float> forward_rotation(const float* values, size_t dim, const Rotation& rotation,
                                    float* norm_out) {
  float norm_squared = 0.0f;
  for (size_t index = 0; index < dim; ++index) norm_squared += values[index] * values[index];
  const float norm = std::sqrt(norm_squared);
  *norm_out = norm;
  std::vector<float> rotated(dim, 0.0f);
  if (norm <= 1.0e-12f) return rotated;
  for (size_t index = 0; index < dim; ++index) {
    rotated[index] = (values[index] / norm) * rotation.signs_in[index];
  }
  fwht(&rotated);
  for (size_t index = 0; index < dim; ++index) rotated[index] *= rotation.signs_out[index];
  return rotated;
}

void append_vector(const float* values, size_t dim, const Rotation& rotation,
                   const std::vector<float>& codebook, MappedCache* cache, bool key,
                   size_t layer, size_t head, size_t token) {
  float norm = 0.0f;
  const auto rotated = forward_rotation(values, dim, rotation, &norm);
  cache->set_norm(key, layer, head, token,
                  float_to_half(std::min(norm, 65504.0f)));
  uint8_t* indices = cache->mutable_index(key, layer, head, token);
  std::memset(indices, 0, cache->packed_width());
  std::vector<float> boundaries;
  boundaries.reserve(codebook.size() - 1);
  for (size_t index = 0; index + 1 < codebook.size(); ++index) {
    boundaries.push_back((codebook[index] + codebook[index + 1]) * 0.5f);
  }
  for (size_t channel = 0; channel < dim; ++channel) {
    const auto found = std::lower_bound(boundaries.begin(), boundaries.end(), rotated[channel]);
    const uint8_t code = static_cast<uint8_t>(found - boundaries.begin());
    const size_t byte = channel / 2;
    if ((channel & 1u) == 0) {
      indices[byte] = code;
    } else {
      indices[byte] |= static_cast<uint8_t>(code << 4);
    }
  }
}

std::vector<float> decode_vector(const MappedCache& cache, bool key, size_t layer,
                                 size_t token, size_t head, const Rotation& rotation,
                                 const std::vector<float>& codebook) {
  const size_t dim = cache.head_dim();
  const uint8_t* packed = cache.index(key, layer, head, token);
  std::vector<float> result(dim);
  for (size_t channel = 0; channel < dim; ++channel) {
    const uint8_t byte = packed[channel / 2];
    const uint8_t index = (channel & 1u) == 0 ? byte & 0x0fu : byte >> 4;
    result[channel] = codebook[index] * rotation.signs_out[channel];
  }
  fwht(&result);
  const float norm = half_to_float(cache.norm(key, layer, head, token));
  for (size_t channel = 0; channel < dim; ++channel) {
    result[channel] *= rotation.signs_in[channel] * norm;
  }
  return result;
}

void normalize_heads_and_rope(std::vector<float>* states, size_t rows, size_t heads,
                              size_t head_dim, const std::vector<float>& norm_weight,
                              const std::vector<float>& cos, const std::vector<float>& sin,
                              float eps) {
  const size_t state_elements =
      checked_product({rows, heads, head_dim}, "normalized head tensor");
  const size_t rope_elements = checked_product({rows, head_dim}, "RoPE tensor");
  if (states->size() != state_elements || norm_weight.size() != head_dim ||
      cos.size() != rope_elements || sin.size() != rope_elements) {
    fail("head norm/RoPE shape mismatch");
  }
  for (size_t row = 0; row < rows; ++row) {
    for (size_t head = 0; head < heads; ++head) {
      const size_t base = (row * heads + head) * head_dim;
      float sum = 0.0f;
      for (size_t channel = 0; channel < head_dim; ++channel) {
        const float value = (*states)[base + channel];
        sum += value * value;
      }
      const float inverse = 1.0f / std::sqrt(sum / static_cast<float>(head_dim) + eps);
      std::vector<float> normalized(head_dim);
      for (size_t channel = 0; channel < head_dim; ++channel) {
        normalized[channel] = (*states)[base + channel] * inverse * norm_weight[channel];
      }
      const size_t half = head_dim / 2;
      for (size_t channel = 0; channel < head_dim; ++channel) {
        const float rotated = channel < half ? -normalized[channel + half]
                                             : normalized[channel - half];
        (*states)[base + channel] =
            normalized[channel] * cos[row * head_dim + channel] +
            rotated * sin[row * head_dim + channel];
      }
    }
  }
}

void run_rmsnorm(const Args& args) {
  const size_t rows = size_arg(args, "rows");
  const size_t dim = size_arg(args, "dim");
  const size_t elements = checked_product({rows, dim}, "RMSNorm input");
  const auto input = read_f32(required(args, "input"), elements);
  const auto weight = read_f32(required(args, "weight"), dim);
  std::vector<float> output;
  rmsnorm_rows(input, weight, rows, dim, float_arg(args, "eps"), &output);
  write_f32(required(args, "output"), output);
}

void run_add_rmsnorm(const Args& args) {
  const size_t rows = size_arg(args, "rows");
  const size_t dim = size_arg(args, "dim");
  const size_t count = checked_product({rows, dim}, "add-RMSNorm input");
  const auto residual = read_f32(required(args, "residual"), count);
  const auto branch = read_f32(required(args, "branch"), count);
  const auto weight = read_f32(required(args, "weight"), dim);
  std::vector<float> sum(count);
  for (size_t index = 0; index < count; ++index) sum[index] = residual[index] + branch[index];
  write_f32(required(args, "residual-output"), sum);
  std::vector<float> normalized;
  rmsnorm_rows(sum, weight, rows, dim, float_arg(args, "eps"), &normalized);
  write_f32(required(args, "norm-output"), normalized);
}

void run_silu_mul(const Args& args) {
  const size_t count = size_arg(args, "count");
  const auto gate = read_f32(required(args, "gate"), count);
  const auto up = read_f32(required(args, "up"), count);
  std::vector<float> output(count);
  for (size_t index = 0; index < count; ++index) {
    const float value = gate[index];
    output[index] = (value / (1.0f + std::exp(-value))) * up[index];
  }
  write_f32(required(args, "output"), output);
}

void run_add(const Args& args) {
  const size_t count = size_arg(args, "count");
  const auto a = read_f32(required(args, "a"), count);
  const auto b = read_f32(required(args, "b"), count);
  std::vector<float> output(count);
  for (size_t index = 0; index < count; ++index) output[index] = a[index] + b[index];
  write_f32(required(args, "output"), output);
}

Rotation load_rotation(const Args& args, const std::string& prefix, size_t head_dim) {
  return Rotation{read_f32(required(args, prefix + "-signs-in"), head_dim),
                  read_f32(required(args, prefix + "-signs-out"), head_dim)};
}

void run_attention(const Args& args) {
  const size_t rows = size_arg(args, "rows");
  const size_t query_heads = size_arg(args, "num-query-heads");
  const size_t kv_heads = size_arg(args, "num-kv-heads");
  const size_t head_dim = size_arg(args, "head-dim");
  const size_t num_layers = size_arg(args, "num-layers");
  const size_t layer = size_arg(args, "layer-index");
  const size_t max_cache_tokens = size_arg(args, "max-cache-tokens");
  const size_t position_start = size_arg(args, "position-start");
  const bool valid_wht_dimension =
      head_dim >= 2 && (head_dim & (head_dim - 1u)) == 0;
  if (rows == 0 || query_heads == 0 || kv_heads == 0 || query_heads % kv_heads != 0 ||
      !valid_wht_dimension || max_cache_tokens == 0) {
    fail("attention requires a power-of-two head_dim of at least 2 and query heads "
         "divisible by KV heads");
  }
  if (num_layers == 0 || layer >= num_layers ||
      rows > std::numeric_limits<uint32_t>::max() ||
      query_heads > std::numeric_limits<uint32_t>::max() ||
      num_layers > std::numeric_limits<uint32_t>::max() ||
      kv_heads > std::numeric_limits<uint32_t>::max() ||
      head_dim > std::numeric_limits<uint32_t>::max() ||
      max_cache_tokens > std::numeric_limits<uint32_t>::max() ||
      position_start > std::numeric_limits<uint32_t>::max()) {
    fail("device KV layer/shape arguments are outside the supported range");
  }
  if (rows > max_cache_tokens) fail("device KV cache capacity exceeded");
  const size_t groups = query_heads / kv_heads;
  const size_t query_elements =
      checked_product({rows, query_heads, head_dim}, "query projection");
  const size_t kv_elements = checked_product({rows, kv_heads, head_dim}, "KV projection");
  const size_t rope_elements = checked_product({rows, head_dim}, "RoPE coefficients");
  std::vector<float> query = read_f32(required(args, "q"), query_elements);
  std::vector<float> key = read_f32(required(args, "k"), kv_elements);
  const std::vector<float> value = read_f32(required(args, "v"), kv_elements);
  const auto q_weight = read_f32(required(args, "q-norm-weight"), head_dim);
  const auto k_weight = read_f32(required(args, "k-norm-weight"), head_dim);
  const auto cos = read_f32(required(args, "cos"), rope_elements);
  const auto sin = read_f32(required(args, "sin"), rope_elements);
  const float eps = float_arg(args, "eps");
  normalize_heads_and_rope(&query, rows, query_heads, head_dim, q_weight, cos, sin, eps);
  normalize_heads_and_rope(&key, rows, kv_heads, head_dim, k_weight, cos, sin, eps);

  const Rotation key_rotation = load_rotation(args, "k", head_dim);
  const Rotation value_rotation = load_rotation(args, "v", head_dim);
  const auto codebook = read_f32(required(args, "codebook"), 16);
  const auto abi_id = parse_abi_id(required(args, "abi-id"));
  MappedCache cache(required(args, "cache"), static_cast<uint32_t>(num_layers),
                    static_cast<uint32_t>(kv_heads), static_cast<uint32_t>(head_dim),
                    static_cast<uint32_t>(max_cache_tokens), abi_id);
  const size_t past = cache.sequence(layer);
  if (position_start != past) {
    fail("position-start " + std::to_string(position_start) +
         " does not match committed cache length " + std::to_string(past));
  }
  if (rows > max_cache_tokens - past) fail("device KV cache capacity exceeded");
  std::cout << "DEVICE_KV_ATTACH abi=" << required(args, "abi-id")
            << " layer=" << layer << " sequence=" << past
            << " generation=" << cache.generation(layer)
            << " created=" << (cache.created() ? 1 : 0) << " file_bytes=" << cache.bytes()
            << " inode=" << cache.inode() << " mmap_alignment=" << kCacheAlignment << '\n';
  const auto started = std::chrono::steady_clock::now();
  const float scaling = float_arg(args, "scale");
  std::vector<float> output(query_elements, 0.0f);
  std::vector<float> scores;
  for (size_t row = 0; row < rows; ++row) {
    const size_t allowed = past + row + 1;
    for (size_t query_head = 0; query_head < query_heads; ++query_head) {
      const size_t kv_head = query_head / groups;
      const float* q = &query[(row * query_heads + query_head) * head_dim];
      scores.assign(allowed, 0.0f);
      float maximum = -std::numeric_limits<float>::infinity();
      for (size_t position = 0; position < allowed; ++position) {
        std::vector<float> decoded;
        const float* k = nullptr;
        if (position < past) {
          decoded = decode_vector(cache, true, layer, position, kv_head, key_rotation, codebook);
          k = decoded.data();
        } else {
          k = &key[((position - past) * kv_heads + kv_head) * head_dim];
        }
        float dot = 0.0f;
        for (size_t channel = 0; channel < head_dim; ++channel) dot += q[channel] * k[channel];
        scores[position] = dot * scaling;
        maximum = std::max(maximum, scores[position]);
      }
      float denominator = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      float* out = &output[(row * query_heads + query_head) * head_dim];
      for (size_t position = 0; position < allowed; ++position) {
        std::vector<float> decoded;
        const float* v = nullptr;
        if (position < past) {
          decoded = decode_vector(cache, false, layer, position, kv_head, value_rotation, codebook);
          v = decoded.data();
        } else {
          v = &value[((position - past) * kv_heads + kv_head) * head_dim];
        }
        const float probability = scores[position] / denominator;
        for (size_t channel = 0; channel < head_dim; ++channel) {
          out[channel] += probability * v[channel];
        }
      }
    }
  }
  write_f32(required(args, "output"), output);

  for (size_t row = 0; row < rows; ++row) {
    for (size_t head = 0; head < kv_heads; ++head) {
      const size_t token = past + row;
      append_vector(&key[(row * kv_heads + head) * head_dim], head_dim, key_rotation,
                    codebook, &cache, true, layer, head, token);
      append_vector(&value[(row * kv_heads + head) * head_dim], head_dim, value_rotation,
                    codebook, &cache, false, layer, head, token);
    }
  }
  const uint32_t committed = static_cast<uint32_t>(past + rows);
  cache.commit(layer, committed);
  const uint64_t qnn_kv_elements = checked_mul_u64(kv_elements, 2u, "QNN KV transfer");
  const uint64_t qnn_to_cpu_bytes = checked_mul_u64(
      checked_add_u64(query_elements, qnn_kv_elements, "QNN-to-CPU transfer"),
      sizeof(float), "QNN-to-CPU transfer");
  const uint64_t qnn_kv_bytes =
      checked_mul_u64(qnn_kv_elements, sizeof(float), "QNN KV transfer");
  const uint64_t cpu_to_qnn_bytes =
      checked_mul_u64(query_elements, sizeof(float), "CPU-to-QNN transfer");
  const uint64_t cache_vector_bytes = checked_mul_u64(
      2u, checked_add_u64(cache.packed_width(), sizeof(uint16_t), "cache vector payload"),
      "cache vector payload");
  const uint64_t cache_read_bytes = checked_mul_u64(
      checked_mul_u64(past, kv_heads, "cache read payload"), cache_vector_bytes,
      "cache read payload");
  const uint64_t cache_append_bytes = checked_mul_u64(
      checked_mul_u64(rows, kv_heads, "cache append payload"), cache_vector_bytes,
      "cache append payload");
  std::cout << "DEVICE_KV_COMMIT abi=" << required(args, "abi-id") << " layer=" << layer
            << " position=" << position_start << " rows=" << rows << " before=" << past
            << " after=" << committed << " generation=" << cache.generation(layer)
            << " file_bytes=" << cache.bytes() << " inode=" << cache.inode() << '\n';
  std::cout << "DEVICE_KV_IO layer=" << layer
            << " bridge=f32_file qnn_native=ufxp16 qnn_to_cpu_calls=3"
            << " qnn_to_cpu_bytes=" << qnn_to_cpu_bytes << " qnn_kv_bytes=" << qnn_kv_bytes
            << " cpu_to_qnn_calls=1 cpu_to_qnn_bytes=" << cpu_to_qnn_bytes
            << " layout_copy_calls=0 layout_copy_bytes=0 cache_read_bytes="
            << cache_read_bytes << " cache_append_bytes=" << cache_append_bytes
            << " cache_full_rewrite_bytes=0\n";
  const double milliseconds = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
  std::cout << "CPU_TQ_ATTENTION rows=" << rows << " past=" << past
            << " cache=" << committed << " milliseconds=" << milliseconds << '\n';
}

void usage() {
  std::cerr << "usage: tq-phase2-cpu <rmsnorm|attention|add-rmsnorm|silu-mul|add> "
               "--name value ...\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      usage();
      return 2;
    }
    const std::string command = argv[1];
    const Args args = parse_args(argc, argv, 2);
    if (command == "rmsnorm") {
      run_rmsnorm(args);
    } else if (command == "attention") {
      run_attention(args);
    } else if (command == "add-rmsnorm") {
      run_add_rmsnorm(args);
    } else if (command == "silu-mul") {
      run_silu_mul(args);
    } else if (command == "add") {
      run_add(args);
    } else {
      usage();
      fail("unknown command: " + command);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "tq-phase2-cpu: " << error.what() << '\n';
    return 1;
  }
}
