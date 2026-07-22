// Copyright (c) 2026.
//
// Minimal Android/host CPU half of the Phase-2 one-decoder-layer vertical
// slice.  QNN's qnn-net-run executes every Linear on HTP; this executable
// performs the operations between those graphs on the application CPU:
// RMSNorm, Q/K head norms, RoPE, a packed tq4-lm-wht KV cache, causal GQA
// attention, residual adds, and the SiLU/gate product.
//
// It deliberately uses raw float32 files as the boundary ABI.  That makes the
// first on-device integration auditable.  It is not the resident/zero-copy
// runtime or the HTP fused attention planned for later phases.

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::array<char, 8> kCacheMagic = {'T', 'Q', 'K', 'V', '4', 'W', '1', '\0'};
constexpr uint32_t kCacheVersion = 1;

using Args = std::unordered_map<std::string, std::string>;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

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
  size_t consumed = 0;
  const auto value = std::stoull(text, &consumed);
  if (consumed != text.size()) fail("invalid integer for --" + name + ": " + text);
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
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) fail("cannot open " + path + ": " + std::strerror(errno));
  const auto bytes = stream.tellg();
  if (bytes < 0 || static_cast<uint64_t>(bytes) != expected * sizeof(float)) {
    fail(path + " has " + std::to_string(static_cast<long long>(bytes)) +
         " bytes; expected " + std::to_string(expected * sizeof(float)));
  }
  stream.seekg(0);
  std::vector<float> values(expected);
  stream.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(bytes));
  if (!stream) fail("failed reading " + path);
  return values;
}

void write_f32(const std::string& path, const std::vector<float>& values) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) fail("cannot create " + path + ": " + std::strerror(errno));
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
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
  if (input.size() != rows * dim || weight.size() != dim) fail("RMSNorm shape mismatch");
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

struct PackedCache {
  uint32_t heads = 0;
  uint32_t head_dim = 0;
  uint32_t sequence = 0;
  std::vector<uint16_t> key_norms;
  std::vector<uint8_t> key_indices;
  std::vector<uint16_t> value_norms;
  std::vector<uint8_t> value_indices;
};

template <typename T>
void write_scalar(std::ofstream* stream, const T& value) {
  stream->write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template <typename T>
T read_scalar(std::ifstream* stream) {
  T value{};
  stream->read(reinterpret_cast<char*>(&value), sizeof(value));
  if (!*stream) fail("truncated cache header");
  return value;
}

PackedCache load_cache(const std::string& path, uint32_t heads, uint32_t head_dim) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return PackedCache{heads, head_dim, 0, {}, {}, {}, {}};
  std::array<char, 8> magic{};
  stream.read(magic.data(), magic.size());
  if (!stream || magic != kCacheMagic) fail("invalid TurboQuant cache magic in " + path);
  const uint32_t version = read_scalar<uint32_t>(&stream);
  PackedCache cache;
  cache.heads = read_scalar<uint32_t>(&stream);
  cache.head_dim = read_scalar<uint32_t>(&stream);
  cache.sequence = read_scalar<uint32_t>(&stream);
  if (version != kCacheVersion || cache.heads != heads || cache.head_dim != head_dim) {
    fail("TurboQuant cache metadata does not match this layer");
  }
  const size_t vectors = static_cast<size_t>(cache.sequence) * heads;
  const size_t packed_width = (head_dim + 1u) / 2u;
  cache.key_norms.resize(vectors);
  cache.key_indices.resize(vectors * packed_width);
  cache.value_norms.resize(vectors);
  cache.value_indices.resize(vectors * packed_width);
  stream.read(reinterpret_cast<char*>(cache.key_norms.data()),
              static_cast<std::streamsize>(cache.key_norms.size() * sizeof(uint16_t)));
  stream.read(reinterpret_cast<char*>(cache.key_indices.data()),
              static_cast<std::streamsize>(cache.key_indices.size()));
  stream.read(reinterpret_cast<char*>(cache.value_norms.data()),
              static_cast<std::streamsize>(cache.value_norms.size() * sizeof(uint16_t)));
  stream.read(reinterpret_cast<char*>(cache.value_indices.data()),
              static_cast<std::streamsize>(cache.value_indices.size()));
  if (!stream) fail("truncated TurboQuant cache payload in " + path);
  char extra = 0;
  if (stream.read(&extra, 1)) fail("unexpected trailing bytes in TurboQuant cache " + path);
  return cache;
}

void save_cache(const std::string& path, const PackedCache& cache) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) fail("cannot create cache " + path);
  stream.write(kCacheMagic.data(), kCacheMagic.size());
  write_scalar(&stream, kCacheVersion);
  write_scalar(&stream, cache.heads);
  write_scalar(&stream, cache.head_dim);
  write_scalar(&stream, cache.sequence);
  stream.write(reinterpret_cast<const char*>(cache.key_norms.data()),
               static_cast<std::streamsize>(cache.key_norms.size() * sizeof(uint16_t)));
  stream.write(reinterpret_cast<const char*>(cache.key_indices.data()),
               static_cast<std::streamsize>(cache.key_indices.size()));
  stream.write(reinterpret_cast<const char*>(cache.value_norms.data()),
               static_cast<std::streamsize>(cache.value_norms.size() * sizeof(uint16_t)));
  stream.write(reinterpret_cast<const char*>(cache.value_indices.data()),
               static_cast<std::streamsize>(cache.value_indices.size()));
  if (!stream) fail("failed writing cache " + path);
}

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
                   const std::vector<float>& codebook, std::vector<uint16_t>* norms,
                   std::vector<uint8_t>* indices) {
  float norm = 0.0f;
  const auto rotated = forward_rotation(values, dim, rotation, &norm);
  norms->push_back(float_to_half(std::min(norm, 65504.0f)));
  const size_t old_size = indices->size();
  indices->resize(old_size + (dim + 1) / 2, 0);
  std::vector<float> boundaries;
  boundaries.reserve(codebook.size() - 1);
  for (size_t index = 0; index + 1 < codebook.size(); ++index) {
    boundaries.push_back((codebook[index] + codebook[index + 1]) * 0.5f);
  }
  for (size_t channel = 0; channel < dim; ++channel) {
    const auto found = std::lower_bound(boundaries.begin(), boundaries.end(), rotated[channel]);
    const uint8_t code = static_cast<uint8_t>(found - boundaries.begin());
    const size_t byte = old_size + channel / 2;
    if ((channel & 1u) == 0) {
      (*indices)[byte] = code;
    } else {
      (*indices)[byte] |= static_cast<uint8_t>(code << 4);
    }
  }
}

std::vector<float> decode_vector(const PackedCache& cache, bool key, size_t token, size_t head,
                                 const Rotation& rotation,
                                 const std::vector<float>& codebook) {
  const size_t dim = cache.head_dim;
  const size_t packed_width = (dim + 1) / 2;
  const size_t vector_index = token * cache.heads + head;
  const auto& packed = key ? cache.key_indices : cache.value_indices;
  const auto& norms = key ? cache.key_norms : cache.value_norms;
  std::vector<float> result(dim);
  const size_t packed_base = vector_index * packed_width;
  for (size_t channel = 0; channel < dim; ++channel) {
    const uint8_t byte = packed[packed_base + channel / 2];
    const uint8_t index = (channel & 1u) == 0 ? byte & 0x0fu : byte >> 4;
    result[channel] = codebook[index] * rotation.signs_out[channel];
  }
  fwht(&result);
  const float norm = half_to_float(norms[vector_index]);
  for (size_t channel = 0; channel < dim; ++channel) {
    result[channel] *= rotation.signs_in[channel] * norm;
  }
  return result;
}

void normalize_heads_and_rope(std::vector<float>* states, size_t rows, size_t heads,
                              size_t head_dim, const std::vector<float>& norm_weight,
                              const std::vector<float>& cos, const std::vector<float>& sin,
                              float eps) {
  if (states->size() != rows * heads * head_dim || norm_weight.size() != head_dim ||
      cos.size() != rows * head_dim || sin.size() != rows * head_dim) {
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
  const auto input = read_f32(required(args, "input"), rows * dim);
  const auto weight = read_f32(required(args, "weight"), dim);
  std::vector<float> output;
  rmsnorm_rows(input, weight, rows, dim, float_arg(args, "eps"), &output);
  write_f32(required(args, "output"), output);
}

void run_add_rmsnorm(const Args& args) {
  const size_t rows = size_arg(args, "rows");
  const size_t dim = size_arg(args, "dim");
  const size_t count = rows * dim;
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
  if (query_heads == 0 || kv_heads == 0 || query_heads % kv_heads != 0 || head_dim % 2 != 0) {
    fail("attention requires even head_dim and query heads divisible by KV heads");
  }
  const size_t groups = query_heads / kv_heads;
  std::vector<float> query = read_f32(required(args, "q"), rows * query_heads * head_dim);
  std::vector<float> key = read_f32(required(args, "k"), rows * kv_heads * head_dim);
  const std::vector<float> value =
      read_f32(required(args, "v"), rows * kv_heads * head_dim);
  const auto q_weight = read_f32(required(args, "q-norm-weight"), head_dim);
  const auto k_weight = read_f32(required(args, "k-norm-weight"), head_dim);
  const auto cos = read_f32(required(args, "cos"), rows * head_dim);
  const auto sin = read_f32(required(args, "sin"), rows * head_dim);
  const float eps = float_arg(args, "eps");
  normalize_heads_and_rope(&query, rows, query_heads, head_dim, q_weight, cos, sin, eps);
  normalize_heads_and_rope(&key, rows, kv_heads, head_dim, k_weight, cos, sin, eps);

  const Rotation key_rotation = load_rotation(args, "k", head_dim);
  const Rotation value_rotation = load_rotation(args, "v", head_dim);
  const auto codebook = read_f32(required(args, "codebook"), 16);
  PackedCache cache = load_cache(required(args, "cache"), static_cast<uint32_t>(kv_heads),
                                 static_cast<uint32_t>(head_dim));
  const size_t past = cache.sequence;
  const auto started = std::chrono::steady_clock::now();
  const float scaling = float_arg(args, "scale");
  std::vector<float> output(rows * query_heads * head_dim, 0.0f);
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
          decoded = decode_vector(cache, true, position, kv_head, key_rotation, codebook);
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
          decoded = decode_vector(cache, false, position, kv_head, value_rotation, codebook);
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
      append_vector(&key[(row * kv_heads + head) * head_dim], head_dim, key_rotation,
                    codebook, &cache.key_norms, &cache.key_indices);
      append_vector(&value[(row * kv_heads + head) * head_dim], head_dim, value_rotation,
                    codebook, &cache.value_norms, &cache.value_indices);
    }
  }
  cache.sequence += static_cast<uint32_t>(rows);
  save_cache(required(args, "cache"), cache);
  const double milliseconds = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
  std::cout << "CPU_TQ_ATTENTION rows=" << rows << " past=" << past
            << " cache=" << cache.sequence << " milliseconds=" << milliseconds << '\n';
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
