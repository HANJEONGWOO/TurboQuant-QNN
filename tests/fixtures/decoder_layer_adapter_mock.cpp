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
  uint32_t deregister_api_calls = 0;
  uint32_t context_frees = 0;
  uint32_t metadata_frees = 0;
  uint32_t fail_at_register = 0;
  bool partial_register_failure = false;
  uint32_t fail_at_deregister = 0;
  std::map<void*, int> fds;
  std::map<Qnn_MemHandle_t, Qnn_ContextHandle_t> active;
  std::map<Qnn_MemHandle_t, uint64_t> offsets;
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
                                     Qnn_Tensor_t* outputs, uint32_t count, Qnn_ProfileHandle_t profile,
                                     Qnn_SignalHandle_t) {
  assert(graph != nullptr);
  assert((g_config.profile_level == 0 && profile == nullptr) || mock.profiles.count(profile) == 1);
  for (uint32_t i = 0; i < count; ++i) assert(mock.active.count(outputs[i].v1.memHandle) == 1);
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
    if (mock.partial_register_failure) {
      handle[0] = reinterpret_cast<Qnn_MemHandle_t>(uintptr_t{1000} + ++mock.registered_handles);
      assert(mock.active.emplace(handle[0], context).second);
      const auto* htp = static_cast<const QnnMemHtp_Descriptor_t*>(descriptor[0].customInfo);
      mock.offsets.emplace(handle[0], htp->sharedBufferConfig.offset);
    }
    return QNN_COMMON_ERROR_GENERAL;
  }
  for (uint32_t i = 0; i < count; ++i) {
    handle[i] = reinterpret_cast<Qnn_MemHandle_t>(uintptr_t{1000} + ++mock.registered_handles);
    assert(mock.active.emplace(handle[i], context).second);
    const auto* htp = static_cast<const QnnMemHtp_Descriptor_t*>(descriptor[i].customInfo);
    mock.offsets.emplace(handle[i], htp->sharedBufferConfig.offset);
  }
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t deregister_mock(const Qnn_MemHandle_t* handles, uint32_t count) {
  assert(count > 0 && count <= 256);
  ++mock.deregister_api_calls;
  bool failure = false;
  for (uint32_t i = 0; i < count; ++i) {
    const auto found = mock.active.find(handles[i]);
    assert(found != mock.active.end());  // catches double-free and unknown handles
    assert(mock.freed_contexts.count(found->second) == 0);
    mock.active.erase(found);
    assert(mock.offsets.erase(handles[i]) == 1);
    ++mock.deregister_calls;
    failure = failure || mock.deregister_calls == mock.fail_at_deregister;
  }
  return failure ? QNN_COMMON_ERROR_GENERAL : QNN_SUCCESS;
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

void rolling_slots_contract(const std::string& variant) {
  assert(!tqmem::slot_registration_rolling);
  tqmem::slot_registration_rolling = true;
  tqmem::batched = variant == "batched" || variant == "partial_batch" ||
                   variant == "batch_release_failure";
  g_config.qnn.graphExecute = graph_execute_mock;
  std::vector<uint8_t> allocation(8192, 0);
  alignas(8) uint8_t controls[128]{};
  uint8_t workspace[64]{};
  uint32_t packed_dims[] = {1, 1, 1, 64};
  uint32_t norm_dims[] = {1, 1, 1, 1};
  uint32_t hidden_dims[] = {1, 1, 1, 16};
  std::vector<std::string> names;
  for (const char* prefix : {"current_packed_k_h", "current_packed_v_h",
                              "current_norm_k_h", "current_norm_v_h"}) {
    for (uint32_t head = 0; head < 8; ++head) {
      char name[64]{};
      std::snprintf(name, sizeof(name), "%s%03u", prefix, head);
      names.emplace_back(name);
    }
  }
  auto session = std::make_unique<Session>();
  session->rows = 1; session->slot_count = 4;
  session->control.data = controls; session->control.bytes = sizeof(controls);
  auto& kv = session->kv;
  kv.allocation_base = allocation.data(); kv.allocation_bytes = allocation.size();
  kv.max_tokens = 4; kv.num_layers = 1; kv.num_kv_heads = 8; kv.head_dim = 128;
  kv.packed_k_offset = 256; kv.packed_v_offset = 2304;
  kv.k_metadata_offset = 4352; kv.v_metadata_offset = 4416;
  kv.packed_layer_stride = 2048; kv.packed_head_stride = 256; kv.packed_token_bytes = 64;
  kv.metadata_layer_stride = 64; kv.metadata_head_stride = 8; kv.metadata_token_bytes = 2;
  kv.sequence_metadata = allocation.data() + 4480;
  session->shards.push_back(make_shard(1));
  auto graph = make_layer(session->shards[0].get());
  graph->graph = reinterpret_cast<Qnn_GraphHandle_t>(uintptr_t{6000});
  graph->rolling_slots = true;
  auto stable = tensor(hidden_dims);
  register_tensor(graph.get(), &stable, workspace, sizeof(workspace), 0, sizeof(workspace));
  const auto stable_handle = stable.v1.memHandle;
  for (size_t i = 0; i < names.size(); ++i) {
    auto output = tensor(i < 16 ? packed_dims : norm_dims,
                         i < 16 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16);
    output.v1.name = names[i].c_str();
    if (i < 16) {
      output.v1.quantizeParams = {QNN_DEFINITION_DEFINED,
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
          {.scaleOffsetEncoding = {.scale = 1.0f, .offset = 0}}};
    }
    graph->outputs.push_back(output);
  }
  // The eager template is immutable; only its per-position clone gets handles.
  bind_rolling_slot(session.get(), graph.get(), 0, 0, false);
  assert(graph->slot_outputs.empty() && graph->rolling_outputs.size() == 32);
  for (const auto& output : graph->outputs) assert(output.v1.memHandle == nullptr);
  assert(g_counters.slot_registrations == 32 && g_counters.slot_live_handles == 32);
  assert(g_counters.slot_peak_handles == 32 && mock.active.size() == 33);
  assert(g_counters.invocation_mem_registrations == 0);
  session->layers.push_back(std::move(graph));
  g_session = session.get();
  g_sessions.emplace(1, std::move(session));
  auto check_offsets = [&](uint32_t position) {
    const auto& outputs = g_session->layers[0]->rolling_outputs;
    const uint64_t planes[] = {256, 2304, 4352, 4416};
    for (size_t i = 0; i < outputs.size(); ++i) {
      const uint64_t head_stride = i < 16 ? 256 : 8;
      const uint64_t token_bytes = i < 16 ? 64 : 2;
      const uint64_t expected = planes[i / 8] + (i % 8) * head_stride + position * token_bytes;
      assert(mock.offsets.at(outputs[i].v1.memHandle) == expected);
    }
  };
  check_offsets(0);
  char error[1024]{};
  assert(tq_decoder_layer_htp_execute(1, 0, 0, 1, error, sizeof(error)) == TQ_STATUS_OK);
  assert(mock.graph_calls == 1 && g_counters.invocation_mem_registrations == 0);
  uint32_t committed = 1;
  std::memcpy(g_session->kv.sequence_metadata, &committed, sizeof(committed));
  const auto pristine = allocation;
  const bool registration_failure = variant == "scalar_failure" || variant == "partial_batch";
  const bool release_failure = variant == "release_failure" || variant == "batch_release_failure";
  if (registration_failure) {
    mock.fail_at_register = mock.register_calls + (tqmem::batched ? 1U : 8U);
    mock.partial_register_failure = variant == "partial_batch";
  }
  if (release_failure) mock.fail_at_deregister = mock.deregister_calls + 8;
  if (variant == "graph_failure") mock.profile_failure = "graph";
  const auto release_api_before = mock.deregister_api_calls;
  auto status = tq_decoder_layer_htp_execute(1, 0, 1, 2, error, sizeof(error));
  if (!registration_failure)
    assert(mock.deregister_api_calls - release_api_before == (tqmem::batched ? 1U : 32U));
  else if (variant == "partial_batch")
    assert(mock.deregister_api_calls - release_api_before == 2); // prior slot + partial batch cleanup
  const bool expected_failure = registration_failure || release_failure || variant == "graph_failure";
  assert((status == TQ_STATUS_OK) == !expected_failure);
  assert(allocation == pristine); // No host payload copy or metadata commit.
  assert(mock.active.count(stable_handle) == 1);
  if (registration_failure || release_failure) {
    assert(mock.graph_calls == 1 && g_counters.slot_live_handles == 0);
    assert(mock.active.size() == 1 && !g_session->layers[0]->rolling_slot_valid);
  }
  if (expected_failure) {
    assert(g_session->next_layer == 0 && !g_session->layers[0]->output_valid);
    const auto registrations = g_counters.slot_registrations;
    mock.fail_at_register = 0; mock.fail_at_deregister = 0; mock.profile_failure.clear();
    assert(tq_decoder_layer_htp_execute(1, 0, 1, 2, error, sizeof(error)) == TQ_STATUS_OK);
    if (variant == "graph_failure") assert(g_counters.slot_registrations == registrations);
  }
  assert(g_counters.slot_live_handles == 32 && g_counters.slot_peak_handles == 32);
  check_offsets(1);
  assert(g_counters.slot_registrations - g_counters.slot_deregistrations == 32);
  assert(g_counters.persistent_mem_registrations == g_counters.slot_registrations + 1);
  assert(g_counters.invocation_mem_registrations == g_counters.slot_registrations - 32);
  const auto before_reset = mock.registered_handles;
  // Warmup reset can move backwards; current outputs must bind the old offset
  // anew, rather than using deregistered handles from an eager slot list.
  committed = 0;
  std::memcpy(g_session->kv.sequence_metadata, &committed, sizeof(committed));
  assert(tq_decoder_layer_htp_execute(1, 0, 0, 1, error, sizeof(error)) == TQ_STATUS_OK);
  assert(mock.registered_handles == before_reset + 32);
  check_offsets(0);
  const auto before_invalid = mock.register_calls;
  assert(tq_decoder_layer_htp_execute(1, 0, 4, 5, error, sizeof(error)) != TQ_STATUS_OK);
  assert(mock.register_calls == before_invalid);
  tq_decoder_layer_htp_reset_counters();
  assert(g_counters.slot_live_handles == 32 && g_counters.slot_peak_handles == 32);
  assert(g_counters.slot_registrations == 0 && g_counters.slot_deregistrations == 0);
  g_session = nullptr;
  g_sessions.clear();
  assert(g_counters.slot_live_handles == 0 && g_counters.slot_deregistrations == 32);
  assert(mock.active.empty() && mock.registered_handles == mock.deregister_calls);
}

void rolling_binding_policy() {
  uint32_t identity = 0;
  for (const bool rolling : {false, true}) {
    tqmem::slot_registration_rolling = rolling;
    for (const uint32_t rows : {1U, 128U}) {
      tq_decoder_layer_htp_reset_counters();
      std::vector<uint8_t> allocation(270656, 0);
      const uint64_t hidden_bytes = uint64_t{rows} * 16 * 4;
      const uint64_t query_bytes = uint64_t{rows} * 128 * 4;
      std::vector<uint8_t> workspace(static_cast<size_t>(2 * hidden_bytes + 2 * query_bytes), 0);
      alignas(8) uint8_t controls[128]{};
      uint32_t hidden_dims[] = {1, 1, rows, 16};
      uint32_t query_dims[] = {1, rows, 1, 128};
      uint32_t scalar_dims[] = {1, 1, 1, 1};
      uint32_t past_packed_dims[] = {1, 8, 256, 64};
      uint32_t past_norm_dims[] = {1, 8, 256, 1};
      uint32_t packed_dims[] = {1, 1, rows, 64};
      uint32_t norm_dims[] = {1, 1, rows, 1};
      Session session;
      session.rows = rows; session.slot_count = rows == 1 ? 3U : 2U;
      session.control.data = controls; session.control.bytes = sizeof(controls);
      auto& kv = session.kv;
      kv.allocation_base = allocation.data(); kv.allocation_bytes = allocation.size();
      kv.max_tokens = 256; kv.num_layers = 1; kv.num_kv_heads = 8; kv.head_dim = 128;
      kv.packed_k_offset = 256; kv.packed_v_offset = 131328;
      kv.k_metadata_offset = 262400; kv.v_metadata_offset = 266496;
      kv.packed_layer_stride = 131072; kv.packed_head_stride = 16384; kv.packed_token_bytes = 64;
      kv.metadata_layer_stride = 4096; kv.metadata_head_stride = 512; kv.metadata_token_bytes = 2;
      kv.sequence_metadata = allocation.data() + 270592;
      auto& w = session.workspace;
      w.allocation_base = workspace.data(); w.allocation_bytes = workspace.size();
      w.rows = rows; w.hidden_size = 16; w.query_heads = 1; w.kv_heads = 8; w.head_dim = 128;
      auto view = [&](uint64_t offset, uint64_t bytes) {
        TqDecoderResidentTensor result{};
        result.data = workspace.data() + offset; result.offset = offset; result.bytes = bytes;
        result.element_count = bytes / 4; result.data_type = TQ_DECODER_TENSOR_FLOAT32;
        return result;
      };
      w.hidden_a = view(0, hidden_bytes); w.hidden_b = view(hidden_bytes, hidden_bytes);
      w.query = view(2 * hidden_bytes, query_bytes);
      w.attention_context = view(2 * hidden_bytes + query_bytes, query_bytes);
      session.shards.push_back(make_shard(++identity));
      auto layer = make_layer(session.shards[0].get());
      std::vector<std::string> names; names.reserve(64);
      auto named = [&](const std::string& name, uint32_t* dims, Qnn_DataType_t type) {
        names.push_back(name);
        auto value = tensor(dims, type); value.v1.name = names.back().c_str();
        if (type == QNN_DATATYPE_UFIXED_POINT_8)
          value.v1.quantizeParams = {QNN_DEFINITION_DEFINED, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
              {.scaleOffsetEncoding = {.scale = 1.0f, .offset = 0}}};
        return value;
      };
      layer->inputs.push_back(named("hidden_in", hidden_dims, QNN_DATATYPE_FLOAT_32));
      for (const auto* name : {"position", "sequence_length"})
        layer->inputs.push_back(named(name, scalar_dims, QNN_DATATYPE_INT_32));
      for (const auto* name : {"past_packed_k", "past_packed_v"})
        layer->inputs.push_back(named(name, past_packed_dims, QNN_DATATYPE_UFIXED_POINT_8));
      for (const auto* name : {"past_norm_k", "past_norm_v"})
        layer->inputs.push_back(named(name, past_norm_dims, QNN_DATATYPE_FLOAT_16));
      layer->outputs.push_back(named("hidden_out", hidden_dims, QNN_DATATYPE_FLOAT_32));
      for (const auto* name : {"query", "attention_context"})
        layer->outputs.push_back(named(name, query_dims, QNN_DATATYPE_FLOAT_32));
      for (uint32_t plane = 0; plane < 4; ++plane) {
        const char* prefixes[] = {"current_packed_k_h", "current_packed_v_h",
                                   "current_norm_k_h", "current_norm_v_h"};
        for (uint32_t head = 0; head < 8; ++head) {
          char name[64]{}; std::snprintf(name, sizeof(name), "%s%03u", prefixes[plane], head);
          layer->outputs.push_back(named(name, plane < 2 ? packed_dims : norm_dims,
              plane < 2 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16));
        }
      }
      bind_io(&session, layer.get(), 0);
      const bool expected_rolling = rolling && rows == 1;
      assert(layer->rolling_slots == expected_rolling);
      assert(layer->slot_outputs.size() == (expected_rolling ? 0U : session.slot_count));
      assert(layer->rolling_slot_valid == expected_rolling);
      assert(g_counters.persistent_mem_registrations ==
          10 + 32 * (expected_rolling ? 1U : session.slot_count));
      assert(g_counters.slot_live_handles == (expected_rolling ? 32U : 0U));
    }
  }
  assert(g_counters.slot_live_handles == 0 && mock.active.empty());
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
  else if (selected == "rolling_binding_policy") rolling_binding_policy();
  else if (selected.rfind("rolling_", 0) == 0) rolling_slots_contract(selected.substr(8));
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
