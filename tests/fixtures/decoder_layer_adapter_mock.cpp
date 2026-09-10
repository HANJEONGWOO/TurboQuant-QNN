// Compile the production adapter in this translation unit to exercise its
// internal registration/RAII logic. Only QNN and rpcmem calls are mocked.
// This test is not evidence of HTP numerical correctness or kernel execution.
#include "tq_decoder_layer_htp.cpp"

#include <cassert>
#include <iostream>

namespace {
struct MockState {
  uint32_t register_calls = 0;
  uint32_t registered_handles = 0;
  uint32_t deregister_calls = 0;
  uint32_t context_frees = 0;
  uint32_t metadata_frees = 0;
  uint32_t fail_at_register = 0;
  std::map<void*, int> fds;
  std::map<Qnn_MemHandle_t, Qnn_ContextHandle_t> active;
  std::set<Qnn_ContextHandle_t> freed_contexts;
  std::map<QnnSystemContext_Handle_t, Qnn_ContextHandle_t> metadata_contexts;
  std::string profile_failure;
  uint32_t profiles_created = 0;
  uint32_t profiles_freed = 0;
  uint32_t graph_calls = 0;
  std::set<Qnn_ProfileHandle_t> profiles;
};
MockState mock;

Qnn_ErrorHandle_t profile_create_mock(Qnn_BackendHandle_t, QnnProfile_Level_t level,
                                     Qnn_ProfileHandle_t* profile) {
  assert(level == QNN_PROFILE_LEVEL_BASIC || level == QNN_PROFILE_LEVEL_DETAILED);
  *profile = reinterpret_cast<Qnn_ProfileHandle_t>(uintptr_t{5000} + ++mock.profiles_created);
  assert(mock.profiles.insert(*profile).second);
  return mock.profile_failure == "create" ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
}

Qnn_ErrorHandle_t profile_free_mock(Qnn_ProfileHandle_t profile) {
  assert(mock.profiles.erase(profile) == 1);
  ++mock.profiles_freed;
  // A backend can report an error after destroying its state. The adapter
  // must fail closed without attempting a second free during unwinding.
  return mock.profile_failure == "free" ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
}

Qnn_ErrorHandle_t profile_events_mock(Qnn_ProfileHandle_t profile,
                                     const QnnProfile_EventId_t** ids, uint32_t* count) {
  assert(mock.profiles.count(profile) == 1);
  static const QnnProfile_EventId_t events[] = {100};
  *ids = events;
  *count = mock.profile_failure == "excess" ? ProfileEvents::kMaximumEvents + 1 : 1;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t profile_children_mock(QnnProfile_EventId_t id,
                                       const QnnProfile_EventId_t** ids, uint32_t* count) {
  static const QnnProfile_EventId_t child[] = {101};
  static const QnnProfile_EventId_t ancestor[] = {100};
  *ids = id == 100 ? child : ancestor;
  *count = id == 100 || mock.profile_failure == "cycle" ? 1 : 0;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t profile_data_mock(QnnProfile_EventId_t id, QnnProfile_EventData_t* data) {
  assert(id == 100 || id == 101);
  data->type = id == 100 ? QNN_PROFILE_EVENTTYPE_EXECUTE : QNN_PROFILE_EVENTTYPE_NODE;
  data->unit = QNN_PROFILE_EVENTUNIT_MICROSEC;
  data->value = id == 100 ? 1000 : 900;
  data->identifier = id == 100 ? "graph\n\"root\"\\tail" : "node\t\001\177";
  return mock.profile_failure == "event_data" ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
}

Qnn_ErrorHandle_t graph_execute_mock(Qnn_GraphHandle_t graph, const Qnn_Tensor_t*, uint32_t,
                                     Qnn_Tensor_t*, uint32_t, Qnn_ProfileHandle_t profile,
                                     Qnn_SignalHandle_t) {
  assert(graph != nullptr);
  assert((g_config.profile_level == 0 && profile == nullptr) || mock.profiles.count(profile) == 1);
  ++mock.graph_calls;
  return mock.profile_failure == "graph" ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
}

int fd_mock(void* allocation) {
  return mock.fds.emplace(allocation, static_cast<int>(mock.fds.size()) + 10).first->second;
}

Qnn_ErrorHandle_t register_mock(Qnn_ContextHandle_t context,
                                const Qnn_MemDescriptor_t* descriptor,
                                uint32_t count, Qnn_MemHandle_t* handle) {
  assert(context != nullptr && mock.freed_contexts.count(context) == 0);
  assert(count > 0 && count <= 256);
  for (uint32_t i = 0; i < count; ++i) {
    assert(descriptor[i].memType == QNN_MEM_TYPE_CUSTOM);
    const auto* htp = static_cast<const QnnMemHtp_Descriptor_t*>(descriptor[i].customInfo);
    assert(htp != nullptr && htp->type == QNN_HTP_MEM_SHARED_BUFFER);
    assert(htp->sharedBufferConfig.fd >= 0 && htp->sharedBufferConfig.offset < htp->size);
    handle[i] = nullptr;
  }
  ++mock.register_calls;
  if (mock.register_calls == mock.fail_at_register) {
    return QNN_COMMON_ERROR_GENERAL;
  }
  for (uint32_t i = 0; i < count; ++i) {
    handle[i] = reinterpret_cast<Qnn_MemHandle_t>(uintptr_t{1000} + ++mock.registered_handles);
    assert(mock.active.emplace(handle[i], context).second);
  }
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

void batch_contract(bool failure) {
  if (failure) mock.fail_at_register = 2;
  bool rejected = false;
  {
    Session session;
    session.shards.push_back(make_shard(1));
    auto layer = make_layer(session.shards[0].get());
    layer->defer_registrations = true;
    uint8_t allocation[32768]{};
    uint32_t dims[] = {1, 1, 1, 16};
    std::vector<Qnn_Tensor_t> tensors(512, tensor(dims));
    try {
      for (size_t i = 0; i < tensors.size(); ++i)
        register_tensor(layer.get(), &tensors[i], allocation, sizeof(allocation), i * 64, 64);
      flush_registrations(layer.get());
    } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected == failure);
    assert(mock.register_calls == 2 && tqmem::batch_calls == 2);
    assert(mock.active.size() == (failure ? 256 : 512));
    if (!failure) {
      std::set<Qnn_MemHandle_t> handles;
      for (const auto& t : tensors) assert(handles.insert(t.v1.memHandle).second && t.v1.memHandle != nullptr);
    }
  }
  assert(mock.active.empty());
  assert(mock.deregister_calls == (failure ? 256 : 512));
}

void retention_contract() {
  const std::vector<std::string> names{"a", "b", "c", "d"};
  tqresidency::policy = {};
  assert(tqresidency::select(names, true, 0).size() == 1);
  tqresidency::policy = {true, true, 2, 1};
  const auto selected = tqresidency::select(names, true, 0);
  assert(selected.size() == 3 && selected[2] == nullptr);
  assert(std::string(selected[0]) == "a" && std::string(selected[1]) == "b");
  assert(tqresidency::select(names, false, 0).size() == 1);
  assert(tqresidency::select(names, true, 1).size() == 1);
  tqresidency::policy = {true, false, 256, 2};
  assert(tqresidency::select(names, false, 1).size() == 5);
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

void profiling_environment() {
  assert(unsetenv("TQ_DECODER_LAYER_PROFILE") == 0);
  assert(profile_level_from_environment() == 0);
  for (const auto* value : {"basic", "detailed"}) {
    assert(setenv("TQ_DECODER_LAYER_PROFILE", value, 1) == 0);
    assert(profile_level_from_environment() ==
           (std::strcmp(value, "basic") == 0 ? QNN_PROFILE_LEVEL_BASIC : QNN_PROFILE_LEVEL_DETAILED));
  }
  for (const auto* value : {"", "off", "BASIC", "detailed\ninject"}) {
    assert(setenv("TQ_DECODER_LAYER_PROFILE", value, 1) == 0);
    bool rejected = false;
    try { (void)profile_level_from_environment(); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
  }
  assert(unsetenv("TQ_DECODER_LAYER_PROFILE") == 0);
  assert(profile_json_string(nullptr) == "null");
  bool rejected = false;
  try { (void)profile_json_string(std::string(1025, 'a').c_str()); }
  catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
}

void profiling_execute(const std::string& failure) {
  g_config.qnn.graphExecute = graph_execute_mock;
  g_config.profile_level = failure == "disabled" ? 0 : QNN_PROFILE_LEVEL_DETAILED;
  if (g_config.profile_level != 0) {
    g_config.qnn.profileCreate = profile_create_mock;
    g_config.qnn.profileFree = profile_free_mock;
    g_config.qnn.profileGetEvents = profile_events_mock;
    g_config.qnn.profileGetSubEvents = profile_children_mock;
    g_config.qnn.profileGetEventData = profile_data_mock;
  }
  mock.profile_failure = failure;
  alignas(8) uint8_t controls[128]{};
  uint8_t metadata[128]{};
  g_sessions[128] = std::make_unique<Session>();
  g_session = g_sessions.at(128).get();
  g_session->rows = 128;
  g_session->slot_count = 2;
  g_session->kv.max_tokens = 256;
  g_session->kv.sequence_metadata = metadata;
  g_session->control.data = controls;
  g_session->control.bytes = sizeof(controls);
  for (uint32_t index = 0; index < 2; ++index) {
    auto layer = std::make_unique<Layer>();
    layer->graph = reinterpret_cast<Qnn_GraphHandle_t>(uintptr_t{6000} + index);
    layer->slot_outputs.resize(2);
    g_session->layers.push_back(std::move(layer));
  }
  char error[1024]{};
  const auto status = tq_decoder_layer_htp_execute(128, 0, 0, 128, error, sizeof(error));
  const bool successful = failure == "disabled" || failure == "tree";
  assert((status == TQ_STATUS_OK) == successful);
  assert(g_session->next_layer == (successful ? 1U : 0U));
  assert(g_session->layers[0]->output_valid == successful);
  assert(mock.profiles.empty());
  assert(mock.profiles_created == mock.profiles_freed);
  assert(mock.graph_calls == (failure == "create" ? 0U : 1U));
  assert(g_counters.graph_executes == mock.graph_calls);
  // Profiling failure must not advance metadata or expose graph outputs. A
  // subsequent retry is allowed because uncommitted slots may be overwritten.
  for (const auto value : metadata) assert(value == 0);
  if (!successful) {
    assert(error[0] != '\0');
    mock.profile_failure = "tree";
    assert(tq_decoder_layer_htp_execute(128, 0, 0, 128, error, sizeof(error)) == TQ_STATUS_OK);
  }
  assert(tq_decoder_layer_htp_execute(128, 1, 0, 128, error, sizeof(error)) == TQ_STATUS_OK);
  const uint32_t committed = 128;
  std::memcpy(metadata, &committed, sizeof(committed));
  std::memcpy(metadata + kLayerMetadataBytes, &committed, sizeof(committed));
  assert(tq_decoder_layer_htp_execute(128, 0, 128, 256, error, sizeof(error)) == TQ_STATUS_OK);
  assert(mock.profiles.empty() && mock.profiles_created == mock.profiles_freed);
  assert(g_counters.graph_executes == mock.graph_calls);
  g_session = nullptr;
  g_sessions.clear();
}

void row_shape_schedule() {
  g_config.qnn.graphExecute = graph_execute_mock;
  alignas(8) uint8_t controls[2][128]{};
  uint8_t metadata[128]{};
  for (uint32_t index = 0; index < 2; ++index) {
    const uint32_t rows = index == 0 ? 128U : 1U;
    auto session = std::make_unique<Session>();
    session->rows = rows; session->first_position = index == 0 ? 0U : 128U;
    session->slot_count = index == 0 ? 1U : 2U;
    session->kv.max_tokens = 256; session->kv.sequence_metadata = metadata;
    session->control.data = controls[index]; session->control.bytes = 128;
    for (uint32_t layer = 0; layer < 2; ++layer) {
      auto graph = std::make_unique<Layer>();
      graph->graph = reinterpret_cast<Qnn_GraphHandle_t>(uintptr_t{6000} + layer);
      graph->slot_outputs.resize(session->slot_count);
      session->layers.push_back(std::move(graph));
    }
    g_sessions.emplace(rows, std::move(session));
  }
  char error[1024]{};
  assert(tq_decoder_layer_htp_execute(128, 0, 0, 128, error, sizeof(error)) == TQ_STATUS_OK);
  const auto first_calls = mock.graph_calls;
  // A shape switch in the middle of a layer sweep cannot execute or commit.
  assert(tq_decoder_layer_htp_execute(1, 0, 128, 129, error, sizeof(error)) != TQ_STATUS_OK);
  assert(mock.graph_calls == first_calls && g_session->rows == 128);
  assert(tq_decoder_layer_htp_execute(128, 1, 0, 128, error, sizeof(error)) == TQ_STATUS_OK);
  for (uint32_t position = 128; position < 130; ++position) {
    for (uint32_t layer = 0; layer < 2; ++layer) {
      std::memcpy(metadata + layer*kLayerMetadataBytes, &position, sizeof(position));
      assert(tq_decoder_layer_htp_execute(1, layer, position, position+1, error, sizeof(error)) == TQ_STATUS_OK);
    }
  }
  assert(mock.graph_calls == 6);
  assert(tq_decoder_layer_htp_execute(1, 0, 130, 131, error, sizeof(error)) != TQ_STATUS_OK);
  assert(tq_decoder_layer_htp_execute(16, 0, 0, 16, error, sizeof(error)) != TQ_STATUS_OK);
  assert(mock.graph_calls == 6);
  for (uint32_t layer = 0; layer < 2; ++layer) {
    uint32_t actual = 0;
    std::memcpy(&actual, metadata + layer*kLayerMetadataBytes, sizeof(actual));
    assert(actual == 129); // Logical commit remains application-owned.
  }
  g_session = nullptr;
  g_sessions.clear();
}
}  // namespace

int main(int argc, char** argv) {
  assert(argc == 2);
  install_mock();
  const std::string selected = argv[1];
  if (selected == "plan_selection") {
    assert(tq_decoder_layer_htp_set_split(1) != TQ_STATUS_OK);
    g_config.configured = true;
    assert(tq_decoder_layer_htp_set_split(2) != TQ_STATUS_OK);
    assert(!g_config.split);
    assert(tq_decoder_layer_htp_set_split(1) == TQ_STATUS_OK && g_config.split);
    assert(tq_decoder_layer_htp_set_split(0) == TQ_STATUS_OK && !g_config.split);
    g_sessions[128] = std::make_unique<Session>();
    g_session = g_sessions.at(128).get();
    assert(tq_decoder_layer_htp_set_split(1) != TQ_STATUS_OK && !g_config.split);
    g_session = nullptr;
    g_sessions.clear();
  }
  else if (selected == "dedup") dedup_contract();
  else if (selected == "batch") batch_contract(false);
  else if (selected == "batch_failure") batch_contract(true);
  else if (selected == "retention") retention_contract();
  else if (selected == "row_shapes") row_shape_schedule();
  else if (selected == "normal_teardown") shared_teardown(false);
  else if (selected == "partial_prepare_failure") shared_teardown(true);
  else if (selected == "profile_environment") profiling_environment();
  else if (selected.rfind("profile_", 0) == 0) profiling_execute(selected.substr(8));
  else return 2;
  assert(mock.active.empty() && mock.metadata_contexts.empty());
  assert(g_counters.invocation_mem_registrations == 0);
  assert(g_counters.host_intermediate_copies == 0);
  std::cout << "DECODER_LAYER_ADAPTER_MOCK PASS case=" << selected << '\n';
}
