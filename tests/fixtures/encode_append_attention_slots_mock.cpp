// Host ownership/schedule test of production adapter; no HTP math is mocked as
// numerical evidence. Real QNN memhandle requests are inspected and freed.
#include "tq_decode_attention_htp.cpp"

#include <cassert>
#include <iostream>

extern "C" uint32_t tq_decode_attention_validate(const TqDecodeAttentionInvocation*) {
  return TQ_STATUS_OK;
}
extern "C" uint32_t tq_kv_append_validate(const TqKvAppendInvocation*) {
  return TQ_STATUS_OK;
}
extern "C" uint32_t tq_kv_layout_describe(const TqKvBufferDescriptor*, TqKvLayoutDescriptor*, char*, uint64_t) {
  return TQ_STATUS_INVALID_ARGUMENT;
}

namespace {
struct Record { Qnn_ContextHandle_t context; uint64_t offset; uint64_t bytes; };
std::map<Qnn_MemHandle_t, Record> active;
uint32_t calls = 0, deregistrations = 0, fail_at = 0;

Qnn_ErrorHandle_t reg(Qnn_ContextHandle_t context, const Qnn_MemDescriptor_t* descriptor,
                     uint32_t count, Qnn_MemHandle_t* handle) {
  assert(count == 1 && descriptor->memType == QNN_MEM_TYPE_CUSTOM);
  ++calls;
  if (calls == fail_at) { *handle = nullptr; return QNN_COMMON_ERROR_GENERAL; }
  const auto& htp = *static_cast<const QnnMemHtp_Descriptor_t*>(descriptor->customInfo);
  uint64_t bytes = descriptor->dataType == QNN_DATATYPE_FLOAT_16 ? 2u : 1u;
  for (uint32_t i = 0; i < descriptor->memShape.numDim; ++i)
    bytes *= descriptor->memShape.dimSize[i];
  assert(htp.sharedBufferConfig.offset + bytes <= htp.size);
  *handle = reinterpret_cast<Qnn_MemHandle_t>(static_cast<uintptr_t>(calls));
  active.emplace(*handle, Record{context, htp.sharedBufferConfig.offset, bytes});
  return QNN_SUCCESS;
}
Qnn_ErrorHandle_t dereg(const Qnn_MemHandle_t* handles, uint32_t count) {
  assert(count == 1 && active.erase(*handles) == 1);
  ++deregistrations;
  return QNN_SUCCESS;
}
Qnn_ErrorHandle_t free_context(Qnn_ContextHandle_t context, Qnn_ProfileHandle_t) {
  for (const auto& entry : active) assert(entry.second.context != context);
  return QNN_SUCCESS;
}

struct Fixture {
  TqKvBufferDescriptor descriptor{};
  std::array<std::array<Qnn_Tensor_t, 33>, 3> tensors{};
  std::array<std::array<uint32_t, 4>, 3> packed_shapes{};
  std::array<std::array<uint32_t, 4>, 3> norm_shapes{};
  std::array<GraphInfo, 3> infos{};
  Session* session;
  Fixture() {
    g_config.configured = true;
    g_config.fused_tq4 = true;
    descriptor.allocation_identity = 77;
    descriptor.encoding = TQ_KV_ENCODING_TURBOQUANT4;
    descriptor.num_layers = 2;
    descriptor.num_kv_heads = 8;
    descriptor.head_dim = 128;
    descriptor.max_tokens = 1024;
    descriptor.allocation_bytes = 3 * 1024 * 1024;
    auto owned = std::make_unique<Session>();
    session = owned.get();
    session->buffer = descriptor;
    session->query_heads = 32;
    session->owns_runtime = false;
    session->qnn.memRegister = reg;
    session->qnn.memDeRegister = dereg;
    session->qnn.contextFree = free_context;
    session->layout.allocation_bytes = descriptor.allocation_bytes;
    uint64_t base = 256;
    for (auto* plane : {&session->layout.packed_k, &session->layout.packed_v,
                        &session->layout.k_metadata, &session->layout.v_metadata}) {
      plane->offset = base;
      plane->token_bytes = base < 2 * 1024 * 1024 ? 64 : 2;
      plane->head_stride = plane->token_bytes * descriptor.max_tokens;
      plane->layer_stride = plane->head_stride * descriptor.num_kv_heads;
      base += plane->layer_stride * descriptor.num_layers;
    }
    constexpr uint32_t row_shapes[] = {1, 16, 128};
    for (uint32_t index = 0; index < 3; ++index) {
      const uint32_t rows = row_shapes[index];
      auto graph = std::make_unique<Graph>();
      graph->rows = rows;
      graph->tq4 = graph->fused = graph->buffers.ready = true;
      graph->context = reinterpret_cast<Qnn_ContextHandle_t>(uintptr_t{10} + rows);
      packed_shapes[index] = {1, 1, rows, 64};
      norm_shapes[index] = {1, 1, rows, 1};
      for (uint32_t output = 0; output < 32; ++output) {
        auto& tensor = tensors[index][output];
        tensor.version = QNN_TENSOR_VERSION_1;
        tensor.v1.rank = 4;
        tensor.v1.dimensions = output < 16 ? packed_shapes[index].data() : norm_shapes[index].data();
        tensor.v1.dataType = output < 16 ? QNN_DATATYPE_UFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
      }
      infos[index].outputTensors = tensors[index].data();
      infos[index].numOutputTensors = 33;
      graph->info = &infos[index];
      session->graphs.emplace("fused:" + std::to_string(rows), std::move(graph));
    }
    g_sessions.emplace(descriptor.allocation_identity, std::move(owned));
  }
  ~Fixture() { g_sessions.clear(); assert(active.empty()); }
  uint32_t prepare(const std::vector<uint32_t>& rows, const std::vector<uint32_t>& positions) {
    assert(rows.size() == positions.size());
    char error[256]{};
    return tq_encode_append_attention_htp_prepare_slots(&descriptor, rows.data(), positions.data(),
        static_cast<uint32_t>(rows.size()), error, sizeof(error));
  }
};
}

int main(int argc, char** argv) {
  assert(argc == 2);
  const std::string which = argv[1];
  Fixture fixture;
  if (which == "schedule") {
    assert(fixture.prepare({128, 128, 16, 1, 1}, {0, 128, 0, 16, 17}) == TQ_STATUS_OK);
    assert(calls == 5 * 2 * 32 && fixture.session->fused_slots_ready);
    assert(fixture.prepare({128, 1, 1}, {128, 16, 16}) == TQ_STATUS_OK);
    assert(calls == 5 * 2 * 32);
    for (const auto& graph : fixture.session->graphs) {
      for (const auto& slot : graph.second->buffers.current_slots) {
        assert(slot.second.size() == 2);
        for (uint32_t layer = 0; layer < 2; ++layer) {
          for (uint32_t output = 0; output < 32; ++output) {
            const TqKvPlaneDescriptor* planes[] = {&fixture.session->layout.packed_k,
                &fixture.session->layout.packed_v, &fixture.session->layout.k_metadata,
                &fixture.session->layout.v_metadata};
            const auto& plane = *planes[output / 8];
            const auto& record = active.at(slot.second[layer][output].get());
            assert(record.context == graph.second->context);
            assert(record.offset == plane.offset + layer * plane.layer_stride +
                (output % 8) * plane.head_stride + slot.first * plane.token_bytes);
            assert(record.bytes == graph.second->rows * plane.token_bytes);
          }
        }
      }
    }
  } else if (which == "failure") {
    fail_at = 33;
    assert(fixture.prepare({128}, {0}) == TQ_STATUS_EXECUTION_ERROR);
    assert(active.empty() && deregistrations == 32 && !fixture.session->fused_slots_ready);
    fail_at = 0;
    assert(fixture.prepare({128}, {0}) == TQ_STATUS_OK);
    assert(active.size() == 64 && fixture.session->fused_slots_ready);
  } else if (which == "invalid") {
    assert(fixture.prepare({128}, {900}) == TQ_STATUS_INVALID_ARGUMENT);
    assert(fixture.prepare({2}, {0}) == TQ_STATUS_INVALID_ARGUMENT);
    assert(calls == 0);
    fixture.descriptor.num_layers = 36;
    fixture.session->buffer.num_layers = 36;
    std::vector<uint32_t> rows(100, 1), positions(100);
    for (uint32_t i = 0; i < 100; ++i) positions[i] = i;
    assert(fixture.prepare(rows, positions) == TQ_STATUS_INVALID_ARGUMENT);
    assert(calls == 0);
  } else if (which == "unprepared_position") {
    assert(fixture.prepare({128}, {0}) == TQ_STATUS_OK);
    TqKvAppendInvocation append{};
    TqDecodeAttentionInvocation attention{};
    append.kv_buffer = attention.kv_buffer = &fixture.descriptor;
    append.rows = attention.attention_mask.query_rows = 128;
    append.position = attention.attention_mask.query_position = 128;
    attention.attention_mask.sequence_length = 256;
    append.kv_heads = attention.kv_heads = 8;
    append.head_dim = attention.head_dim = 128;
    attention.query_heads = 32;
    char error[256]{};
    attention.error_message = error;
    attention.error_message_bytes = sizeof(error);
    const uint32_t before = calls;
    assert(tq_encode_append_attention_htp(&append, &attention) != TQ_STATUS_OK);
    assert(std::strstr(error, "no prepared current-slot handles") != nullptr);
    assert(calls == before && g_counters.graph_executes == 0 && g_counters.input_copies == 0);
  } else { assert(false); }
  std::cout << "ENCODE_APPEND_ATTENTION_SLOTS PASS " << which << '\n';
}
