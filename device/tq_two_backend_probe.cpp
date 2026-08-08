// =============================================================================
// Phase-3D-B blocker isolation: can ONE process host a QNN backend that
// deserializes the prebuilt Phase-2 W16A16 context binaries AND a second
// backend that registers the KV-append op package and executes an append?
//
// The earlier evidence only covered ONE backend handle with two registration
// orders.  QnnBackend_create is re-entrant; what the documentation forbids is
// loading multiple COPIES of libQnnHtp.so in one process.  This probe therefore
// dlopens libQnnHtp.so exactly once, takes the single provider interface, and
// creates TWO backend handles from it:
//
//   Backend A : contextCreateFromBinary(<real Phase-2 context shard>)
//   Backend B : registerOpPackage(ARM CPU + V81 HTP) -> composeGraphs ->
//               graphFinalize -> ONE real graphExecute writing into an rpcmem
//               buffer (the append canary; a compose that never executes would
//               not prove the HTP path works)
//
// Both orders are exercised:  --order ab  (A then B)   --order ba  (B then A)
//
// Exit 0 only if every requested step succeeded.  Every QNN status is printed
// with its numeric code so a failure names the exact call that broke.
//
// Usage: tq_two_backend_probe --context <shard.bin> --arm <so> --v81 <so>
//                             --model <append_model.so> --order ab|ba
// =============================================================================
#include "QnnInterface.h"
#include "QnnBackend.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnLog.h"
#include "QnnMem.h"
#include "QnnTensor.h"
#include "QnnTypes.h"
#include "HTP/QnnHtpMem.h"

#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

extern "C" {
struct GraphInfo {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
};
}
using GraphInfoPtr = GraphInfo*;
using ComposeFn = int (*)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE,
                          Qnn_ContextHandle_t, const void**, uint32_t,
                          GraphInfoPtr**, uint32_t*, bool, QnnLog_Callback_t,
                          QnnLog_Level_t);
using RpcAllocFn = void* (*)(int, uint32_t, int);
using RpcFreeFn = void (*)(void*);
using RpcToFdFn = int (*)(void*);

void logCb(const char*, QnnLog_Level_t, uint64_t, va_list) {}

Qnn_DataType_t tType(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType;
}
uint32_t tRank(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
}
uint32_t* tDims(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
}
void tSetMem(Qnn_Tensor_t& t, Qnn_MemHandle_t h) {
  if (t.version == QNN_TENSOR_VERSION_1) {
    t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t.v1.memHandle = h;
  } else {
    t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t.v2.memHandle = h;
  }
}

struct Args {
  std::string backend = "libQnnHtp.so";
  std::string arm, v81, model, order = "ab";
  std::vector<std::string> contexts;   // every shard the real runner keeps resident
};

QNN_INTERFACE_VER_TYPE g_q{};
const QnnInterface_t* g_provider = nullptr;

// ---- Backend A: deserialize a real prebuilt Phase-2 context -----------------
bool backend_a(const Args& args, Qnn_BackendHandle_t* out_backend,
               Qnn_DeviceHandle_t* out_device,
               std::vector<Qnn_ContextHandle_t>* out_ctxs) {
  Qnn_LogHandle_t log = nullptr;
  if (g_q.logCreate != nullptr) g_q.logCreate(logCb, QNN_LOG_LEVEL_ERROR, &log);
  Qnn_ErrorHandle_t rc = g_q.backendCreate(log, nullptr, out_backend);
  std::printf("A backendCreate rc=%llu\n", (unsigned long long)rc);
  if (rc != QNN_SUCCESS) return false;
  if (g_q.deviceCreate != nullptr) {
    rc = g_q.deviceCreate(log, nullptr, out_device);
    std::printf("A deviceCreate rc=%llu\n", (unsigned long long)rc);
  }
  // Load EVERY shard, exactly as the full-model runner does: the earlier
  // single-shard result would not have exposed a resource limit that only
  // appears once all eight persistent binaries are resident.
  uint64_t total = 0;
  for (size_t index = 0; index < args.contexts.size(); ++index) {
    std::ifstream stream(args.contexts[index], std::ios::binary);
    if (!stream) {
      std::printf("A FATAL cannot open %s\n", args.contexts[index].c_str());
      return false;
    }
    std::vector<uint8_t> blob((std::istreambuf_iterator<char>(stream)),
                              std::istreambuf_iterator<char>());
    QnnContext_Config_t limit = QNN_CONTEXT_CONFIG_INIT;
    limit.option = QNN_CONTEXT_CONFIG_MEMORY_LIMIT_HINT;
    limit.memoryLimitHint = 512;
    QnnContext_Config_t persistent = QNN_CONTEXT_CONFIG_INIT;
    persistent.option = QNN_CONTEXT_CONFIG_PERSISTENT_BINARY;
    persistent.isPersistentBinary = 1;
    const QnnContext_Config_t* cfgs[] = {&limit, &persistent, nullptr};
    Qnn_ContextHandle_t ctx = nullptr;
    rc = g_q.contextCreateFromBinary(*out_backend, *out_device, cfgs, blob.data(),
                                     blob.size(), &ctx, nullptr);
    total += blob.size();
    std::printf("A shard %zu bytes=%zu contextCreateFromBinary rc=%llu %s\n",
                index, blob.size(), (unsigned long long)rc,
                rc == QNN_SUCCESS ? "OK" : "FAIL");
    if (rc != QNN_SUCCESS) return false;
    out_ctxs->push_back(ctx);
  }
  std::printf("A contexts_resident=%zu total_bytes=%llu\n", out_ctxs->size(),
              (unsigned long long)total);
  return true;
}

// ---- Backend B: op package + composed append graph + one real execute -------
bool backend_b(const Args& args, Qnn_BackendHandle_t* out_backend,
               Qnn_DeviceHandle_t* out_device, Qnn_ContextHandle_t* out_ctx) {
  Qnn_LogHandle_t log = nullptr;
  if (g_q.logCreate != nullptr) g_q.logCreate(logCb, QNN_LOG_LEVEL_ERROR, &log);
  Qnn_ErrorHandle_t rc = g_q.backendCreate(log, nullptr, out_backend);
  std::printf("B backendCreate rc=%llu\n", (unsigned long long)rc);
  if (rc != QNN_SUCCESS) return false;
  rc = g_q.backendRegisterOpPackage(*out_backend, args.arm.c_str(),
                                    "exampleInterfaceProvider", "CPU");
  std::printf("B registerOpPackage(ARM,CPU) rc=%llu %s\n",
              (unsigned long long)rc, rc == QNN_SUCCESS ? "OK" : "FAIL");
  if (rc != QNN_SUCCESS) return false;
  rc = g_q.backendRegisterOpPackage(*out_backend, args.v81.c_str(),
                                    "exampleInterfaceProvider", "HTP");
  std::printf("B registerOpPackage(V81,HTP) rc=%llu %s\n",
              (unsigned long long)rc, rc == QNN_SUCCESS ? "OK" : "FAIL");
  if (rc != QNN_SUCCESS) return false;
  if (g_q.deviceCreate != nullptr) {
    rc = g_q.deviceCreate(log, nullptr, out_device);
    std::printf("B deviceCreate rc=%llu\n", (unsigned long long)rc);
  }
  rc = g_q.contextCreate(*out_backend, *out_device, nullptr, out_ctx);
  std::printf("B contextCreate rc=%llu %s\n", (unsigned long long)rc,
              rc == QNN_SUCCESS ? "OK" : "FAIL");
  if (rc != QNN_SUCCESS) return false;

  void* dl = dlopen(args.model.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (dl == nullptr) {
    std::printf("B FATAL dlopen(model) %s\n", dlerror());
    return false;
  }
  auto compose = reinterpret_cast<ComposeFn>(dlsym(dl, "QnnModel_composeGraphs"));
  if (compose == nullptr) {
    std::printf("B FATAL no QnnModel_composeGraphs\n");
    return false;
  }
  GraphInfoPtr* list = nullptr;
  uint32_t count = 0;
  const int compose_rc = compose(*out_backend, g_q, *out_ctx, nullptr, 0, &list,
                                 &count, false, logCb, QNN_LOG_LEVEL_ERROR);
  std::printf("B composeGraphs rc=%d graphs=%u %s\n", compose_rc, count,
              (compose_rc == 0 && count > 0) ? "OK" : "FAIL");
  if (compose_rc != 0 || count == 0 || list == nullptr) return false;
  GraphInfo* gi = list[0];
  rc = g_q.graphFinalize(gi->graph, nullptr, nullptr);
  std::printf("B graphFinalize rc=%llu %s\n", (unsigned long long)rc,
              rc == QNN_SUCCESS ? "OK" : "FAIL");
  if (rc != QNN_SUCCESS) return false;

  // ---- the canary: one real execute into rpcmem ----------------------------
  void* rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
  if (rpc == nullptr) {
    std::printf("B FATAL dlopen(libcdsprpc.so)\n");
    return false;
  }
  auto ralloc = reinterpret_cast<RpcAllocFn>(dlsym(rpc, "rpcmem_alloc"));
  auto rfree = reinterpret_cast<RpcFreeFn>(dlsym(rpc, "rpcmem_free"));
  auto rtofd = reinterpret_cast<RpcToFdFn>(dlsym(rpc, "rpcmem_to_fd"));
  if (ralloc == nullptr || rfree == nullptr || rtofd == nullptr) {
    std::printf("B FATAL rpcmem symbols\n");
    return false;
  }
  auto elems = [](const Qnn_Tensor_t& t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < tRank(t); ++i) n *= tDims(t)[i];
    return n;
  };
  // Element width must come from the tensor's own dtype: an fp16 KV slot is two
  // bytes per element, and under-sizing the shared buffer makes memRegister
  // reject the descriptor (which is what an earlier revision of this probe did).
  auto width = [](Qnn_DataType_t type) -> uint32_t {
    switch (type) {
      case QNN_DATATYPE_FLOAT_32:
      case QNN_DATATYPE_INT_32:
      case QNN_DATATYPE_UINT_32:
      case QNN_DATATYPE_UFIXED_POINT_32:
      case QNN_DATATYPE_SFIXED_POINT_32: return 4;
      case QNN_DATATYPE_FLOAT_16:
      case QNN_DATATYPE_INT_16:
      case QNN_DATATYPE_UINT_16:
      case QNN_DATATYPE_UFIXED_POINT_16:
      case QNN_DATATYPE_SFIXED_POINT_16: return 2;
      default: return 1;
    }
  };
  const uint32_t in_width = width(tType(gi->inputTensors[0]));
  const uint32_t out_width = width(tType(gi->outputTensors[0]));
  const uint64_t in_bytes = elems(gi->inputTensors[0]) * in_width;
  const uint64_t out_bytes = elems(gi->outputTensors[0]) * out_width;
  std::printf("B tensor geometry in_elems=%llu in_width=%u out_elems=%llu "
              "out_width=%u in_bytes=%llu out_bytes=%llu\n",
              (unsigned long long)elems(gi->inputTensors[0]), in_width,
              (unsigned long long)elems(gi->outputTensors[0]), out_width,
              (unsigned long long)in_bytes, (unsigned long long)out_bytes);
  void* in_buf = ralloc(25, 1, static_cast<int>(in_bytes));
  void* out_buf = ralloc(25, 1, static_cast<int>(out_bytes));
  if (in_buf == nullptr || out_buf == nullptr) {
    std::printf("B FATAL rpcmem_alloc\n");
    return false;
  }
  std::memset(in_buf, 0, static_cast<size_t>(in_bytes));
  std::memset(out_buf, 0xC3, static_cast<size_t>(out_bytes));
  if (in_width == sizeof(float)) {
    float* values = static_cast<float*>(in_buf);
    for (uint64_t i = 0; i < elems(gi->inputTensors[0]); ++i) {
      values[i] = 0.5f - static_cast<float>(i % 7) * 0.125f;
    }
  }

  auto reg = [&](void* buffer, uint64_t bytes, const Qnn_Tensor_t& tmpl,
                 Qnn_MemHandle_t* handle) {
    QnnMemHtp_Descriptor_t htp;
    std::memset(&htp, 0, sizeof(htp));
    htp.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp.size = bytes;
    htp.sharedBufferConfig.fd = rtofd(buffer);
    htp.sharedBufferConfig.offset = 0;
    Qnn_MemDescriptor_t desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.memShape.numDim = tRank(tmpl);
    desc.memShape.dimSize = tDims(tmpl);
    desc.memShape.shapeConfig = nullptr;
    desc.dataType = tType(tmpl);
    desc.memType = QNN_MEM_TYPE_CUSTOM;
    desc.customInfo = &htp;
    return g_q.memRegister(*out_ctx, &desc, 1, handle);
  };
  Qnn_MemHandle_t h_in = nullptr, h_out = nullptr;
  rc = reg(in_buf, in_bytes, gi->inputTensors[0], &h_in);
  std::printf("B memRegister(in) rc=%llu\n", (unsigned long long)rc);
  if (rc != QNN_SUCCESS) return false;
  rc = reg(out_buf, out_bytes, gi->outputTensors[0], &h_out);
  std::printf("B memRegister(out) rc=%llu\n", (unsigned long long)rc);
  if (rc != QNN_SUCCESS) return false;

  Qnn_Tensor_t in0 = gi->inputTensors[0];
  Qnn_Tensor_t out0 = gi->outputTensors[0];
  tSetMem(in0, h_in);
  tSetMem(out0, h_out);
  rc = g_q.graphExecute(gi->graph, &in0, 1, &out0, 1, nullptr, nullptr);
  std::printf("B graphExecute rc=%llu %s\n", (unsigned long long)rc,
              rc == QNN_SUCCESS ? "OK" : "FAIL");
  if (rc != QNN_SUCCESS) return false;
  bool wrote = false;
  const uint8_t* written = static_cast<const uint8_t*>(out_buf);
  for (uint64_t i = 0; i < out_bytes; ++i) {
    if (written[i] != 0xC3) { wrote = true; break; }
  }
  std::printf("B APPEND_CANARY wrote_output=%d\n", wrote ? 1 : 0);
  g_q.memDeRegister(&h_in, 1);
  g_q.memDeRegister(&h_out, 1);
  rfree(in_buf);
  rfree(out_buf);
  return wrote;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--backend") args.backend = next();
    else if (a == "--context") args.contexts.push_back(next());
    else if (a == "--arm") args.arm = next();
    else if (a == "--v81") args.v81 = next();
    else if (a == "--model") args.model = next();
    else if (a == "--order") args.order = next();
  }
  // ONE copy of libQnnHtp.so for the whole process.
  void* lib = dlopen(args.backend.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (lib == nullptr) {
    std::printf("FATAL dlopen(%s): %s\n", args.backend.c_str(), dlerror());
    return 2;
  }
  auto get = reinterpret_cast<Qnn_ErrorHandle_t (*)(const QnnInterface_t***,
                                                    uint32_t*)>(
      dlsym(lib, "QnnInterface_getProviders"));
  const QnnInterface_t** providers = nullptr;
  uint32_t count = 0;
  if (get == nullptr || get(&providers, &count) != QNN_SUCCESS || count == 0) {
    std::printf("FATAL QnnInterface_getProviders\n");
    return 2;
  }
  g_provider = providers[0];
  g_q = g_provider->QNN_INTERFACE_VER_NAME;
  std::printf("TWO_BACKEND_PROBE order=%s single_libQnnHtp=1 providers=%u\n",
              args.order.c_str(), count);

  Qnn_BackendHandle_t ba = nullptr, bb = nullptr;
  Qnn_DeviceHandle_t da = nullptr, db = nullptr;
  std::vector<Qnn_ContextHandle_t> ca;
  Qnn_ContextHandle_t cb = nullptr;
  bool ok_a = false, ok_b = false;
  if (args.order == "ab") {
    ok_a = backend_a(args, &ba, &da, &ca);
    ok_b = ok_a ? backend_b(args, &bb, &db, &cb) : false;
    if (!ok_a) std::printf("SKIP B (A already failed)\n");
  } else {
    ok_b = backend_b(args, &bb, &db, &cb);
    ok_a = ok_b ? backend_a(args, &ba, &da, &ca) : false;
    if (!ok_b) std::printf("SKIP A (B already failed)\n");
  }
  const bool pass = ok_a && ok_b;
  std::printf("RESULT order=%s backend_a=%s backend_b=%s contexts=%zu verdict=%s\n",
              args.order.c_str(), ok_a ? "OK" : "FAIL", ok_b ? "OK" : "FAIL",
              ca.size(), pass ? "TWO_BACKENDS_COEXIST" : "BLOCKED");
  // Ordered teardown so the process exits cleanly instead of faulting on
  // dangling handles (an unclean exit would muddy the evidence).
  if (cb != nullptr) g_q.contextFree(cb, nullptr);
  for (Qnn_ContextHandle_t handle : ca) g_q.contextFree(handle, nullptr);
  if (db != nullptr && g_q.deviceFree != nullptr) g_q.deviceFree(db);
  if (da != nullptr && g_q.deviceFree != nullptr) g_q.deviceFree(da);
  if (bb != nullptr && g_q.backendFree != nullptr) g_q.backendFree(bb);
  if (ba != nullptr && g_q.backendFree != nullptr) g_q.backendFree(ba);
  std::printf("TEARDOWN_OK\n");
  return pass ? 0 : 1;
}
