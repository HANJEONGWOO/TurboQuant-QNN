// The real ARM adapter is included; only QNN/rpcmem and the separate shared
// validator are mocked. This tests output binding/ownership, not HTP math.
#include "tq_kv_append_htp.cpp"

#include <array>
#include <cassert>
#include <iostream>

namespace {
struct Registration { int fd; uint64_t offset; uint64_t bytes; Qnn_ContextHandle_t context; };
std::map<int, void*> allocations;
std::map<Qnn_MemHandle_t, Registration> registrations;
uint64_t register_calls = 0, deregister_calls = 0, graph_calls = 0;
uint64_t fail_register = 0;
int next_fd = 100;
uint8_t output_pattern = 0x21;

void* alloc_mock(int, uint32_t, int bytes) {
  void* data = std::calloc(1, static_cast<size_t>(bytes));
  allocations.emplace(++next_fd, data);
  return data;
}
void free_mock(void* data) {
  for (auto it = allocations.begin(); it != allocations.end(); ++it) {
    if (it->second == data) {
      for (const auto& item : registrations) assert(item.second.fd != it->first);
      allocations.erase(it);
      break;
    }
  }
  std::free(data);
}
int fd_mock(void* data) {
  for (const auto& item : allocations) if (item.second == data) return item.first;
  return -1;
}
Qnn_ErrorHandle_t register_mock(Qnn_ContextHandle_t context,
                                const Qnn_MemDescriptor_t* descriptor,
                                uint32_t count, Qnn_MemHandle_t* handle) {
  assert(count == 1 && descriptor->memType == QNN_MEM_TYPE_CUSTOM);
  ++register_calls;
  if (register_calls == fail_register) return QNN_COMMON_ERROR_GENERAL;
  const auto* shared = static_cast<const QnnMemHtp_Descriptor_t*>(descriptor->customInfo);
  uint64_t bytes = descriptor->dataType == QNN_DATATYPE_FLOAT_32 ||
      descriptor->dataType == QNN_DATATYPE_INT_32 ? 4u :
      descriptor->dataType == QNN_DATATYPE_FLOAT_16 ? 2u : 1u;
  for (uint32_t index = 0; index < descriptor->memShape.numDim; ++index)
    bytes *= descriptor->memShape.dimSize[index];
  assert(allocations.count(shared->sharedBufferConfig.fd) == 1);
  assert(shared->sharedBufferConfig.offset <= shared->size);
  assert(bytes <= shared->size - shared->sharedBufferConfig.offset);
  *handle = reinterpret_cast<Qnn_MemHandle_t>(uintptr_t{1000} + register_calls);
  registrations.emplace(*handle, Registration{shared->sharedBufferConfig.fd,
      shared->sharedBufferConfig.offset, bytes, context});
  return QNN_SUCCESS;
}
Qnn_ErrorHandle_t deregister_mock(const Qnn_MemHandle_t* handles, uint32_t count) {
  assert(count == 1 && registrations.erase(handles[0]) == 1);
  ++deregister_calls;
  return QNN_SUCCESS;
}
Qnn_ErrorHandle_t context_free_mock(Qnn_ContextHandle_t context, Qnn_ProfileHandle_t) {
  for (const auto& item : registrations) assert(item.second.context != context);
  return QNN_SUCCESS;
}
Qnn_ErrorHandle_t execute_mock(Qnn_GraphHandle_t, const Qnn_Tensor_t*, uint32_t,
                               Qnn_Tensor_t* outputs, uint32_t count,
                               Qnn_ProfileHandle_t, Qnn_SignalHandle_t) {
  ++graph_calls;
  assert(count == 16 || count == 32);
  for (uint32_t index = 0; index < count; ++index) {
    const Qnn_MemHandle_t handle = outputs[index].v1.memHandle;
    const auto& region = registrations.at(handle);
    auto* data = static_cast<uint8_t*>(allocations.at(region.fd));
    // Emulate complete QNN output delivery. The kernel does not need to alias
    // the destination: each registered tensor covers ONLY its current slot.
    std::memset(data + region.offset, output_pattern, static_cast<size_t>(region.bytes));
  }
  return QNN_SUCCESS;
}

struct OwnedGraph {
  std::vector<std::array<uint32_t, 4>> input_dims, output_dims;
  std::vector<std::string> output_names;
  std::vector<Qnn_Tensor_t> inputs, outputs;
  GraphInfo info{};
};
std::map<uint32_t, std::unique_ptr<OwnedGraph>> graph_storage;

void add_graph(Session& session, bool tq4, uint32_t rows) {
  auto storage = std::make_unique<OwnedGraph>();
  const uint32_t ni = tq4 ? 9u : 3u, no = tq4 ? 32u : 16u;
  storage->input_dims.resize(ni);
  storage->output_dims.resize(no);
  storage->inputs.resize(ni);
  storage->outputs.resize(no);
  storage->output_names.resize(no);
  for (uint32_t index = 0; index < ni; ++index) {
    storage->input_dims[index] = index < 2
        ? std::array<uint32_t, 4>{1, rows, 8, 128}
        : std::array<uint32_t, 4>{1, 1, 1, index == ni - 1 ? 1u : (index == 4 || index == 7) ? 16u : 128u};
    auto& tensor = storage->inputs[index];
    tensor = QNN_TENSOR_INIT;
    tensor.v1.rank = 4;
    tensor.v1.dimensions = storage->input_dims[index].data();
    tensor.v1.dataType = index == ni - 1 ? QNN_DATATYPE_INT_32 : QNN_DATATYPE_FLOAT_32;
  }
  const char* names[] = {"packed_k", "packed_v", "norm_k", "norm_v"};
  for (uint32_t index = 0; index < no; ++index) {
    const bool norm = index >= 16;
    storage->output_dims[index] = {1, 1, rows, norm ? 1u : tq4 ? 64u : 128u};
    storage->output_names[index] = std::string(names[index / 8]) + "_h" + std::to_string(index % 8);
    auto& tensor = storage->outputs[index];
    tensor = QNN_TENSOR_INIT;
    tensor.v1.name = storage->output_names[index].c_str();
    tensor.v1.rank = 4;
    tensor.v1.dimensions = storage->output_dims[index].data();
    tensor.v1.dataType = tq4 && !norm ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
  }
  storage->info.inputTensors = storage->inputs.data();
  storage->info.numInputTensors = ni;
  storage->info.outputTensors = storage->outputs.data();
  storage->info.numOutputTensors = no;
  Graph& graph = session.graphs[layer_graph_key(tq4, rows)];
  graph.gi = &storage->info;
  graph.layer = true;
  graph.tq4 = tq4;
  graph.kv_heads = 8;
  graph.ctx = reinterpret_cast<Qnn_ContextHandle_t>(uintptr_t{200} + rows);
  std::string why;
  assert(session.inputs_for(tq4, rows, 8, 128, graph, &why) != nullptr);
  graph_storage.emplace(rows, std::move(storage));
}
}  // namespace

extern "C" uint32_t tq_kv_append_validate(const TqKvAppendInvocation* invocation) {
  if (invocation == nullptr || invocation->kv_buffer == nullptr || invocation->metrics == nullptr)
    return TQ_STATUS_INVALID_ARGUMENT;
  uint32_t committed = 0;
  std::memcpy(&committed, invocation->kv_buffer->sequence_metadata + invocation->layer * 64, 4);
  return invocation->position == committed ? TQ_STATUS_OK : TQ_STATUS_INVALID_ARGUMENT;
}
extern "C" uint32_t tq_kv_layout_describe(const TqKvBufferDescriptor* buffer,
    TqKvLayoutDescriptor*, char*, uint64_t) {
  return buffer != nullptr && buffer->num_layers != 0 && buffer->max_tokens != 0
      ? TQ_STATUS_OK : TQ_STATUS_INVALID_ARGUMENT;
}

int main(int argc, char** argv) {
  assert(argc == 2);
  const bool tq4 = std::string(argv[1]) == "tq4";
  constexpr uint32_t cap = 64, layers = 2, heads = 8;
  TqKvBufferDescriptor b{};
  b.struct_version = TQ_CUSTOM_OP_API_VERSION;
  b.encoding = tq4 ? TQ_KV_ENCODING_TURBOQUANT4 : TQ_KV_ENCODING_FLOAT16;
  b.semantics = TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED;
  b.alignment = 64;
  b.allocation_identity = 77;
  b.num_layers = layers; b.num_kv_heads = heads; b.head_dim = 128; b.max_tokens = cap;
  b.packed_token_bytes = tq4 ? 64u : 256u;
  b.metadata_token_bytes = tq4 ? 2u : 0u;
  b.packed_head_stride = cap * b.packed_token_bytes;
  b.packed_layer_stride = heads * b.packed_head_stride;
  b.metadata_head_stride = cap * b.metadata_token_bytes;
  b.metadata_layer_stride = heads * b.metadata_head_stride;
  b.sequence_metadata_offset = 256;
  b.packed_k_offset = 512;
  b.packed_v_offset = b.packed_k_offset + layers * b.packed_layer_stride;
  b.k_metadata_offset = b.packed_v_offset + layers * b.packed_layer_stride;
  b.v_metadata_offset = b.k_metadata_offset + layers * b.metadata_layer_stride;
  b.allocation_bytes = b.v_metadata_offset + layers * b.metadata_layer_stride + 64;
  std::vector<uint8_t> cache(static_cast<size_t>(b.allocation_bytes), 0xa5);
  b.allocation_base = cache.data(); b.header_metadata = cache.data();
  b.sequence_metadata = cache.data() + b.sequence_metadata_offset;
  b.packed_k_buffer = cache.data() + b.packed_k_offset;
  b.packed_v_buffer = cache.data() + b.packed_v_offset;
  b.k_metadata = tq4 ? cache.data() + b.k_metadata_offset : nullptr;
  b.v_metadata = tq4 ? cache.data() + b.v_metadata_offset : nullptr;
  std::memset(b.sequence_metadata, 0, layers * 64);
  allocations.emplace(77, cache.data());
  g_rpc = dlopen(nullptr, RTLD_NOW);
  g_alloc = alloc_mock; g_free = free_mock; g_tofd = fd_mock;
  g_cfg.set = true; g_cfg.granularity = TQ_EXECUTION_GRANULARITY_LAYER;
  auto session = std::make_unique<Session>();
  session->q.memRegister = register_mock; session->q.memDeRegister = deregister_mock;
  session->q.graphExecute = execute_mock; session->q.contextFree = context_free_mock;
  Session* raw_session = session.get();
  g_sessions.emplace(77, std::move(session));
  add_graph(*raw_session, tq4, 16);
  add_graph(*raw_session, tq4, 1);
  uint32_t rows[] = {16, 1, 1}, positions[] = {0, 16, 17};
  char error[256]{};
  const auto pristine = cache;
  const uint64_t input_regs = registrations.size();
  graph_storage.at(16)->output_dims[0][2] = cap;
  const uint64_t before_bad_shape = register_calls;
  assert(tq_kv_append_htp_prepare_layer_slots(&b, rows, positions, 3, error, sizeof(error)) != TQ_STATUS_OK);
  assert(register_calls == before_bad_shape && cache == pristine);
  graph_storage.at(16)->output_dims[0][2] = 16;
  fail_register = register_calls + 7;
  assert(tq_kv_append_htp_prepare_layer_slots(&b, rows, positions, 3, error, sizeof(error)) != TQ_STATUS_OK);
  assert(raw_session->layer_slots == nullptr && registrations.size() == input_regs && cache == pristine);
  fail_register = 0;
  assert(tq_kv_append_htp_prepare_layer_slots(&b, rows, positions, 3, error, sizeof(error)) == TQ_STATUS_OK);
  const uint64_t expected_slots = layers * 3u * (tq4 ? 32u : 16u);
  assert(registrations.size() == input_regs + expected_slots);
  // Independently derive every plane/head/position destination, rather than
  // merely reusing the adapter's chosen regions as the expected output.
  for (const auto& entry : raw_session->layer_slots->outputs) {
    const uint32_t slot_rows = std::get<0>(entry.first);
    const uint32_t slot_position = std::get<1>(entry.first);
    const uint32_t slot_layer = std::get<2>(entry.first);
    for (size_t index = 0; index < entry.second.handles.size(); ++index) {
      const auto& region = registrations.at(entry.second.handles[index]->get());
      const bool norm = index >= 16;
      const uint64_t base = index < 8 ? b.packed_k_offset : index < 16 ? b.packed_v_offset :
          index < 24 ? b.k_metadata_offset : b.v_metadata_offset;
      const uint64_t layer_stride = norm ? b.metadata_layer_stride : b.packed_layer_stride;
      const uint64_t head_stride = norm ? b.metadata_head_stride : b.packed_head_stride;
      const uint32_t token_bytes = norm ? b.metadata_token_bytes : b.packed_token_bytes;
      assert(region.fd == 77);
      assert(region.offset == base + slot_layer * layer_stride +
          (index % 8) * head_stride + slot_position * token_bytes);
      assert(region.bytes == static_cast<uint64_t>(slot_rows) * token_bytes);
    }
  }
  const uint64_t prepared_calls = register_calls;
  assert(tq_kv_append_htp_prepare_layer_slots(&b, rows, positions, 3, error, sizeof(error)) == TQ_STATUS_OK);
  assert(register_calls == prepared_calls && cache == pristine);
  positions[2] = 18;
  assert(tq_kv_append_htp_prepare_layer_slots(&b, rows, positions, 3, error, sizeof(error)) != TQ_STATUS_OK);
  positions[2] = 17;
  assert(tq_kv_append_htp_prepare_layer_slots(&b, rows, positions, 65537, error, sizeof(error)) != TQ_STATUS_OK);
  assert(register_calls == prepared_calls && cache == pristine);
  std::vector<float> values(16 * heads * 128, 0.25f), signs(128, 1.f), codebook(16);
  for (size_t i = 0; i < codebook.size(); ++i) codebook[i] = static_cast<float>(i) / 16.f;
  TqKvAppendMetrics metrics{};
  TqKvAppendInvocation inv{};
  inv.kv_buffer = &b; inv.k_new = {values.data(), values.size()}; inv.v_new = inv.k_new;
  inv.k_transform = {signs.data(), signs.data(), 128, codebook.data(), 16};
  inv.v_transform = inv.k_transform; inv.kv_heads = heads; inv.head_dim = 128;
  inv.metrics = &metrics; inv.error_message = error; inv.error_message_bytes = sizeof(error);
  for (uint32_t step = 0; step < 3; ++step) {
    inv.rows = rows[step]; inv.position = positions[step];
    inv.k_new.element_count = static_cast<uint64_t>(inv.rows) * heads * 128;
    inv.v_new.element_count = inv.k_new.element_count;
    for (uint32_t layer = 0; layer < layers; ++layer) {
      inv.layer = layer;
      const auto before = cache;
      assert(tq_kv_append_htp(&inv) == TQ_STATUS_OK);
      std::vector<uint8_t> expected = before;
      const auto& slot = raw_session->layer_slots->outputs.at(LayerSlotKey{inv.rows, inv.position, inv.layer});
      for (const auto& handle : slot.handles) {
        const auto& region = registrations.at(handle->get());
        std::memset(expected.data() + region.offset, output_pattern, static_cast<size_t>(region.bytes));
      }
      assert(cache == expected && register_calls == prepared_calls);
      assert(g_counters.transient_mem_registrations == 0);
      uint32_t committed = inv.position + inv.rows;
      std::memcpy(b.sequence_metadata + layer * 64, &committed, 4);
      ++output_pattern;
    }
  }
  assert(graph_calls == 6 && g_counters.graph_executes == 6);
  inv.position = 18; inv.rows = 1; inv.layer = 0;
  const auto before_reject = cache;
  assert(tq_kv_append_htp(&inv) != TQ_STATUS_OK);  // correct position but unprepared
  assert(cache == before_reject && graph_calls == 6 && register_calls == prepared_calls);
  auto different = b; different.packed_k_offset += 64;
  inv.kv_buffer = &different;
  assert(tq_kv_append_htp(&inv) != TQ_STATUS_OK);
  assert(cache == before_reject && graph_calls == 6 && register_calls == prepared_calls);
  g_sessions.clear();
  assert(registrations.empty());
  graph_storage.clear();
  dlclose(g_rpc); g_rpc = nullptr;
  std::cout << "KV_APPEND_SLOTS_ADAPTER_MOCK PASS mode=" << argv[1] << '\n';
}
