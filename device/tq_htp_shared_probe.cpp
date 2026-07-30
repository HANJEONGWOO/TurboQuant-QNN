// =============================================================================
// Phase-3 3A-probe: shared-allocation HTP-write -> CPU-readback probe.
//
// Proves the physical premise behind HTP KV-append: an HTP custom op can write
// into an APPLICATION-OWNED rpcmem/ION allocation, and the CPU can then read the
// SAME allocation with ZERO staging copies, the write bounded to the tensor
// extent (guard bytes preserved), for repeated runs and for both alias
// (in-place) and non-alias (separate) input/output buffers.
//
// It reuses the 3A-execute canary op-package (examples.OpPackage/Relu on V81
// HTP) as the "sentinel writer": output = relu(input). A poison pattern is
// written into the output allocation before execute; correct relu output in the
// tensor extent (and intact poison in the guard tail) proves the HTP actually
// wrote into the app allocation and did not overrun it. The CPU reads back
// directly from the rpcmem pointer returned by rpcmem_alloc -- the identical
// memory QnnMem_register handed to the backend -- so no copy occurs on the
// HTP->CPU path.
//
// This is a feasibility probe, not the KV-append kernel. Intra-allocation slot
// offset addressing (token N -> offset N*stride inside ONE persistent KV
// allocation) lives inside the append op itself and is validated in 3B.
//
// Build (see run script): aarch64-linux-android24-clang++ -std=c++17 -O2
//   -I $QNN/include/QNN -I $QNN/share/QNN/converter/jni tq_htp_shared_probe.cpp
//   -ldl -o tq_htp_shared_probe
// =============================================================================
#include "QnnInterface.h"
#include "QnnBackend.h"
#include "QnnContext.h"
#include "QnnGraph.h"
#include "QnnLog.h"
#include "QnnMem.h"
#include "QnnTensor.h"
#include "QnnTypes.h"

#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

// ---- qnn_wrapper_api GraphInfo ABI (matches share/QNN/converter/jni) --------
extern "C" {
typedef struct GraphInfo {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
} GraphInfo_t;
typedef GraphInfo_t* GraphInfoPtr_t;
}
typedef int (*ComposeFn)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE,
                         Qnn_ContextHandle_t, const void**, uint32_t,
                         GraphInfoPtr_t**, uint32_t*, bool, QnnLog_Callback_t,
                         QnnLog_Level_t);

// ---- rpcmem (libcdsprpc.so) -------------------------------------------------
typedef void* (*RpcAllocFn)(int, uint32_t, int);
typedef void (*RpcFreeFn)(void*);
typedef int (*RpcToFdFn)(void*);
static constexpr int kRpcHeapSystem = 25;      // RPCMEM_HEAP_ID_SYSTEM
static constexpr uint32_t kRpcFlags = 1;       // RPCMEM_DEFAULT_FLAGS

// ---- tensor accessors (v1/v2) ----------------------------------------------
static Qnn_DataType_t tDataType(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType;
}
static uint32_t tRank(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
}
static uint32_t* tDims(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
}
static void tSetMemHandle(Qnn_Tensor_t& t, Qnn_MemHandle_t h) {
  if (t.version == QNN_TENSOR_VERSION_1) {
    t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t.v1.memHandle = h;
  } else {
    t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
    t.v2.memHandle = h;
  }
}

static void logCb(const char*, QnnLog_Level_t, uint64_t, va_list) {}

#define CHECK(cond, msg)                                       \
  do {                                                         \
    if (!(cond)) {                                             \
      std::fprintf(stderr, "PROBE_FATAL: %s\n", msg);          \
      return 2;                                                \
    }                                                          \
  } while (0)

// Number of float elements in the canary I/O tensor (1x1x1x8).
static constexpr uint32_t kN = 8;
static constexpr size_t kTensorBytes = kN * sizeof(float);
static constexpr uint8_t kPoison = 0xA5;    // guard/poison byte
static const float kInput[kN] = {-2.f, -1.f, -0.5f, 0.f, 0.5f, 1.f, 2.f, 3.f};


int main(int argc, char** argv) {
  std::string backendPath = "libQnnHtp.so";
  std::string modelPath = "libqnn_canary_model.so";
  std::string armPkg = "libOpPkgExample_arm.so";
  std::string htpPkg = "libOpPkgExample_v81skel.so";
  std::string provider = "exampleInterfaceProvider";
  int guardBytes = 480;   // trailing guard region in the output allocation
  QnnLog_Level_t logLevel = QNN_LOG_LEVEL_ERROR;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--backend") backendPath = next();
    else if (a == "--model") modelPath = next();
    else if (a == "--arm-pkg") armPkg = next();
    else if (a == "--htp-pkg") htpPkg = next();
    else if (a == "--provider") provider = next();
    else if (a == "--guard") guardBytes = std::stoi(next());
    else if (a == "--verbose") logLevel = QNN_LOG_LEVEL_VERBOSE;
  }

  // ---- load backend + QNN interface ----
  void* bh = dlopen(backendPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  CHECK(bh, dlerror());
  auto getProviders = (Qnn_ErrorHandle_t(*)(const QnnInterface_t***, uint32_t*))
      dlsym(bh, "QnnInterface_getProviders");
  CHECK(getProviders, "QnnInterface_getProviders missing");
  const QnnInterface_t** providers = nullptr;
  uint32_t numProviders = 0;
  CHECK(getProviders(&providers, &numProviders) == QNN_SUCCESS && numProviders,
        "getProviders failed");
  QNN_INTERFACE_VER_TYPE q = providers[0]->QNN_INTERFACE_VER_NAME;

  // ---- rpcmem ----
  void* rh = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
  CHECK(rh, dlerror());
  auto rpcAlloc = (RpcAllocFn)dlsym(rh, "rpcmem_alloc");
  auto rpcFree = (RpcFreeFn)dlsym(rh, "rpcmem_free");
  auto rpcToFd = (RpcToFdFn)dlsym(rh, "rpcmem_to_fd");
  CHECK(rpcAlloc && rpcFree && rpcToFd, "rpcmem symbols missing");

  // ---- log / backend / context ----
  Qnn_LogHandle_t log = nullptr;
  q.logCreate(logCb, logLevel, &log);
  Qnn_BackendHandle_t backend = nullptr;
  CHECK(q.backendCreate(log, nullptr, &backend) == QNN_SUCCESS, "backendCreate");
  // ARM prepare package registers the op for validation/prepare (target CPU);
  // the V81 skel provides the HTP execute kernel. Both are load-bearing.
  CHECK(q.backendRegisterOpPackage(backend, armPkg.c_str(), provider.c_str(),
                                   "CPU") == QNN_SUCCESS,
        "registerOpPackage(ARM)");
  CHECK(q.backendRegisterOpPackage(backend, htpPkg.c_str(), provider.c_str(),
                                   "HTP") == QNN_SUCCESS,
        "registerOpPackage(HTP)");
  Qnn_DeviceHandle_t device = nullptr;
  q.deviceCreate(log, nullptr, &device);
  Qnn_ContextHandle_t context = nullptr;
  CHECK(q.contextCreate(backend, device, nullptr, &context) == QNN_SUCCESS,
        "contextCreate");

  // ---- compose the canary graph ----
  void* mh = dlopen(modelPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  CHECK(mh, dlerror());
  auto compose = (ComposeFn)dlsym(mh, "QnnModel_composeGraphs");
  CHECK(compose, "QnnModel_composeGraphs missing");
  GraphInfoPtr_t* graphs = nullptr;
  uint32_t numGraphs = 0;
  CHECK(compose(backend, q, context, nullptr, 0, &graphs, &numGraphs, false,
                logCb, logLevel) == 0 && numGraphs >= 1,
        "composeGraphs");
  GraphInfo_t& gi = *graphs[0];
  CHECK(gi.numInputTensors == 1 && gi.numOutputTensors == 1,
        "expected 1 input / 1 output tensor");
  CHECK(q.graphFinalize(gi.graph, nullptr, nullptr) == QNN_SUCCESS,
        "graphFinalize");
  std::printf("PROBE graph=%s finalized inputs=%u outputs=%u\n", gi.graphName,
              gi.numInputTensors, gi.numOutputTensors);

  // Expected sentinel = relu(input); values are all exact in fp16.
  float expect[kN];
  for (uint32_t i = 0; i < kN; ++i) expect[i] = kInput[i] > 0 ? kInput[i] : 0.f;

  // ---- helper: register an rpcmem region as an ION memhandle ----
  auto regHandle = [&](void* base, const Qnn_Tensor_t& tmpl,
                       Qnn_MemHandle_t* out) -> bool {
    int fd = rpcToFd(base);
    if (fd < 0) return false;
    Qnn_MemDescriptor_t d;
    std::memset(&d, 0, sizeof(d));
    d.memShape.numDim = tRank(tmpl);
    d.memShape.dimSize = tDims(tmpl);
    d.memShape.shapeConfig = nullptr;
    d.dataType = tDataType(tmpl);
    d.memType = QNN_MEM_TYPE_ION;
    d.ionInfo.fd = fd;
    return q.memRegister(context, &d, 1, out) == QNN_SUCCESS;
  };

  struct Trial { const char* name; bool alias; int allocPad; };
  const Trial trials[] = {
      {"nonalias", false, 0},
      {"nonalias_offset_a", false, 64},   // shift guard/layout: address variation
      {"nonalias_offset_b", false, 256},
      {"alias_inplace", true, 0},
      {"nonalias_repeat", false, 0},
      {"alias_repeat", true, 0},
  };
  int passes = 0, total = 0, totalCopies = 0;
  for (const Trial& t : trials) {
    ++total;
    size_t outAllocBytes = kTensorBytes + (size_t)guardBytes + t.allocPad;
    // --- app-owned allocation(s) ---
    void* outBuf = rpcAlloc(kRpcHeapSystem, kRpcFlags, outAllocBytes);
    CHECK(outBuf, "rpcmem_alloc(out)");
    std::memset(outBuf, kPoison, outAllocBytes);   // poison whole allocation
    void* inBuf = nullptr;
    if (t.alias) {
      inBuf = outBuf;                               // in-place: same allocation
      std::memcpy(inBuf, kInput, kTensorBytes);     // seed input in-place
    } else {
      inBuf = rpcAlloc(kRpcHeapSystem, kRpcFlags, kTensorBytes);
      CHECK(inBuf, "rpcmem_alloc(in)");
      std::memcpy(inBuf, kInput, kTensorBytes);
    }

    Qnn_MemHandle_t inH = nullptr, outH = nullptr;
    CHECK(regHandle(inBuf, gi.inputTensors[0], &inH), "memRegister(in)");
    if (t.alias) {
      outH = inH;   // same physical allocation, same handle
    } else {
      CHECK(regHandle(outBuf, gi.outputTensors[0], &outH), "memRegister(out)");
    }

    Qnn_Tensor_t in = gi.inputTensors[0];
    Qnn_Tensor_t out = gi.outputTensors[0];
    tSetMemHandle(in, inH);
    tSetMemHandle(out, outH);

    std::printf("PROBE trial=%s alias=%d outAlloc=%zu SUBMIT\n", t.name,
                t.alias, outAllocBytes);
    Qnn_ErrorHandle_t rc =
        q.graphExecute(gi.graph, &in, 1, &out, 1, nullptr, nullptr);
    std::printf("PROBE trial=%s COMPLETE rc=%llu\n", t.name,
                (unsigned long long)rc);
    CHECK(rc == QNN_SUCCESS, "graphExecute");

    // --- CPU reads the SAME allocation (zero staging copies) ---
    const float* got = reinterpret_cast<const float*>(outBuf);
    bool sentinelOk = std::memcmp(got, expect, kTensorBytes) == 0;
    // guard tail: bytes after the tensor extent must remain poisoned
    const uint8_t* tail = reinterpret_cast<const uint8_t*>(outBuf) + kTensorBytes;
    bool guardOk = true;
    for (size_t i = 0; i < outAllocBytes - kTensorBytes; ++i)
      if (tail[i] != kPoison) { guardOk = false; break; }
    // For alias, the input seed occupied [0:32) and was overwritten in place by
    // the HTP op; guard tail still applies. Sentinel proves the write landed.
    int copies = 0;  // HTP->CPU path performs no memcpy: outBuf IS tensor memory
    totalCopies += copies;
    std::printf(
        "PROBE trial=%s CPU_READ sentinel_ok=%d guard_ok=%d copies=%d "
        "out=[%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f]\n",
        t.name, sentinelOk, guardOk, copies, got[0], got[1], got[2], got[3],
        got[4], got[5], got[6], got[7]);
    if (sentinelOk && guardOk) ++passes;

    q.memDeRegister(&inH, 1);
    if (!t.alias) q.memDeRegister(&outH, 1);
    if (!t.alias) rpcFree(inBuf);
    rpcFree(outBuf);
  }

  std::printf("PROBE SUMMARY passes=%d/%d total_staging_copies=%d\n", passes,
              total, totalCopies);
  if (graphs) { /* graphs owned by model.so; freed at process exit */ }
  q.contextFree(context, nullptr);
  q.backendFree(backend);
  return passes == total ? 0 : 1;
}
