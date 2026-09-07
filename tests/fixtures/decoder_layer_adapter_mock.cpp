// Compile the production adapter in this translation unit to exercise its
// internal registration/RAII logic. Only QNN and rpcmem calls are mocked.
// This test is not evidence of HTP numerical correctness or kernel execution.
#include "tq_decoder_layer_htp.cpp"

#include <cassert>
#include <iostream>

namespace {
struct MockState {
  uint32_t register_calls = 0;
  uint32_t deregister_calls = 0;
  uint32_t context_frees = 0;
  uint32_t metadata_frees = 0;
  uint32_t fail_at_register = 0;
  std::map<void*, int> fds;
  std::map<Qnn_MemHandle_t, Qnn_ContextHandle_t> active;
  std::set<Qnn_ContextHandle_t> freed_contexts;
  std::map<QnnSystemContext_Handle_t, Qnn_ContextHandle_t> metadata_contexts;
};
MockState mock;

int fd_mock(void* allocation) {
  return mock.fds.emplace(allocation, static_cast<int>(mock.fds.size()) + 10).first->second;
}

Qnn_ErrorHandle_t register_mock(Qnn_ContextHandle_t context,
                                const Qnn_MemDescriptor_t* descriptor,
                                uint32_t count, Qnn_MemHandle_t* handle) {
  assert(context != nullptr && mock.freed_contexts.count(context) == 0);
  assert(count == 1 && descriptor->memType == QNN_MEM_TYPE_CUSTOM);
  const auto* htp = static_cast<const QnnMemHtp_Descriptor_t*>(descriptor->customInfo);
  assert(htp != nullptr && htp->type == QNN_HTP_MEM_SHARED_BUFFER);
  assert(htp->sharedBufferConfig.fd >= 0 && htp->sharedBufferConfig.offset < htp->size);
  ++mock.register_calls;
  if (mock.register_calls == mock.fail_at_register) {
    *handle = nullptr;
    return QNN_COMMON_ERROR_GENERAL;
  }
  *handle = reinterpret_cast<Qnn_MemHandle_t>(uintptr_t{1000} + mock.register_calls);
  assert(mock.active.emplace(*handle, context).second);
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t deregister_mock(const Qnn_MemHandle_t* handles, uint32_t count) {
  assert(count == 1);
  const auto found = mock.active.find(handles[0]);
  assert(found != mock.active.end());  // catches double-free and unknown handles
  assert(mock.freed_contexts.count(found->second) == 0);
  mock.active.erase(found);
  ++mock.deregister_calls;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t context_free_mock(Qnn_ContextHandle_t context, Qnn_ProfileHandle_t) {
  for (const auto& active : mock.active) assert(active.second != context);
  assert(mock.freed_contexts.insert(context).second);
  ++mock.context_frees;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t metadata_free_mock(QnnSystemContext_Handle_t context) {
  assert(mock.freed_contexts.count(mock.metadata_contexts.at(context)) == 1);
  assert(mock.metadata_contexts.erase(context) == 1);
  ++mock.metadata_frees;
  return QNN_SUCCESS;
}

void install_mock() {
  g_config.rpc_fd = fd_mock;
  g_config.qnn.memRegister = register_mock;
  g_config.qnn.memDeRegister = deregister_mock;
  g_config.qnn.contextFree = context_free_mock;
  g_config.system.systemContextFree = metadata_free_mock;
}

std::unique_ptr<Shard> make_shard(uintptr_t identity) {
  auto shard = std::make_unique<Shard>();
  shard->context = reinterpret_cast<Qnn_ContextHandle_t>(identity);
  shard->metadata = reinterpret_cast<QnnSystemContext_Handle_t>(identity + 100);
  assert(mock.metadata_contexts.emplace(shard->metadata, shard->context).second);
  return shard;
}

std::unique_ptr<Layer> make_layer(Shard* shard) {
  auto layer = std::make_unique<Layer>();
  layer->shard = shard;
  layer->context = shard->context;
  return layer;
}

Qnn_Tensor_t tensor(uint32_t* dims, Qnn_DataType_t type = QNN_DATATYPE_FLOAT_32) {
  Qnn_Tensor_t output = QNN_TENSOR_INIT;
  output.v1.rank = 4;
  output.v1.dimensions = dims;
  output.v1.dataType = type;
  return output;
}

void dedup_contract() {
  uint8_t allocation[512]{};
  uint8_t other_allocation[512]{};
  uint32_t dims[] = {1, 1, 1, 16};
  uint32_t reshaped[] = {1, 1, 2, 8};
  {
    Session session;
    session.shards.push_back(make_shard(1));
    session.shards.push_back(make_shard(2));
    auto first = make_layer(session.shards[0].get());
    auto same_context = make_layer(session.shards[0].get());
    auto other_context = make_layer(session.shards[1].get());
    auto input = tensor(dims);
    register_tensor(first.get(), &input, allocation, sizeof(allocation), 0, 64);
    const auto original = input.v1.memHandle;
    auto repeated = tensor(dims);
    register_tensor(same_context.get(), &repeated, allocation, sizeof(allocation), 0, 64);
    assert(repeated.v1.memHandle == original && mock.register_calls == 1);

    auto distinct = [&](Layer* layer, uint8_t* base, uint64_t offset,
                         uint64_t bytes, Qnn_Tensor_t value) {
      const auto before = mock.register_calls;
      register_tensor(layer, &value, base, sizeof(allocation), offset, bytes);
      assert(mock.register_calls == before + 1 && value.v1.memHandle != original);
    };
    // Each registration-key component must independently prevent stale reuse.
    // Byte extent is tested directly at this internal helper; public binding
    // separately validates each tensor's byte count against its shape/type.
    distinct(first.get(), other_allocation, 0, 64, tensor(dims));
    distinct(first.get(), allocation, 64, 64, tensor(dims));
    distinct(first.get(), allocation, 0, 32, tensor(dims));
    distinct(first.get(), allocation, 0, 64, tensor(dims, QNN_DATATYPE_INT_32));
    distinct(first.get(), allocation, 0, 64, tensor(reshaped));
    distinct(other_context.get(), allocation, 0, 64, tensor(dims));
    assert(mock.register_calls == 7 && g_counters.persistent_mem_registrations == 7);
    assert(session.shards[0]->handles.size() == 6 && session.shards[1]->handles.size() == 1);
  }
  assert(mock.active.empty() && mock.deregister_calls == 7);
  assert(mock.context_frees == 2 && mock.metadata_frees == 2);
}

void shared_teardown(bool inject_failure) {
  uint8_t allocation[512]{};
  uint32_t dims[] = {1, 1, 1, 16};
  if (inject_failure) mock.fail_at_register = 4;
  bool rejected = false;
  try {
    Session session;
    session.shards.push_back(make_shard(1));
    for (uint32_t index = 0; index < 4; ++index) {
      auto layer = make_layer(session.shards[0].get());
      auto shared = tensor(dims);
      auto unique = tensor(dims);
      register_tensor(layer.get(), &shared, allocation, sizeof(allocation), 0, 64);
      // Failure on the third layer occurs after two complete borrowed graphs;
      // the new layer and its null placeholder must also unwind safely.
      register_tensor(layer.get(), &unique, allocation, sizeof(allocation),
                      uint64_t{64} * (index + 1), 64);
      session.layers.push_back(std::move(layer));
    }
    assert(session.layers.size() == 4 && session.shards.size() == 1);
    assert(load_shard(&session, "unused-directory", 0, 4) == session.shards[0].get());
  } catch (const std::runtime_error& error) {
    assert(std::string(error.what()).find("memRegister failed") != std::string::npos);
    rejected = true;
  }
  assert(rejected == inject_failure);
  const uint32_t successful = inject_failure ? 3 : 5;
  assert(mock.register_calls == (inject_failure ? 4U : 5U));
  assert(mock.deregister_calls == successful && mock.active.empty());
  assert(g_counters.persistent_mem_registrations == successful);
  assert(mock.context_frees == 1 && mock.metadata_frees == 1);
}
}  // namespace

int main(int argc, char** argv) {
  assert(argc == 2);
  install_mock();
  const std::string selected = argv[1];
  if (selected == "dedup") dedup_contract();
  else if (selected == "normal_teardown") shared_teardown(false);
  else if (selected == "partial_prepare_failure") shared_teardown(true);
  else return 2;
  assert(mock.active.empty() && mock.metadata_contexts.empty());
  assert(g_counters.invocation_mem_registrations == 0);
  assert(g_counters.host_intermediate_copies == 0);
  std::cout << "DECODER_LAYER_ADAPTER_MOCK PASS case=" << selected << '\n';
}
