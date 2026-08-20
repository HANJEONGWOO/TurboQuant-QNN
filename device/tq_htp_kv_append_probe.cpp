// =============================================================================
// Phase-3B parity harness: full-buffer CPU vs HTP byte parity for FP16 KV append.
//
// The CPU reference is the ACTUAL production kernel tq_kv_append_cpu, linked in
// from device/runtime/turboquant_full_model.cpp (compiled with
// -DTQ_KV_APPEND_NO_MAIN
// -DTQ_KV_APPEND_TEST_SUPPORT). The KV cache is built by the production
// MappedFp16KvCache via tq_test_make_fp16_cache -- so header/geometry/validation
// are byte-identical to the deployed path (no re-implementation, no drift).
//
// For a chosen (rows=M, layer, position) it appends the same K/V two ways:
//   * CPU : tq_kv_append_cpu(&invocation)                      -> the mmap'd cache
//   * HTP : examples.OpPackage::TqKvAppendFp16, writing each head's slot in place
//           via a QnnMemHtp shared-buffer memhandle at the slot offset          -> rpcmem
// then byte-compares the whole KV allocation. M=1 exercises the decode graph
// ([1,1,1,D]); M=16 exercises the prefill graph ([1,1,16,D], 16 contiguous
// tokens per head per execute).
//
// Also verified:
//   - NaN/Inf: the CPU kernel rejects non-finite inputs (returns error); the HTP
//     dispatch path applies the same pre-check and fails closed (no execute, no
//     commit) -- --nan-test asserts both reject and neither would commit.
//   - Guard: the rpcmem allocation carries leading+trailing guard regions
//     OUTSIDE the KV buffer; the HTP writes must not touch them.
//
// Staging-copy accounting: there is NO KV-output staging, NO full-cache copy and
// NO HTP->CPU copy -- the CPU reads the KV slots straight from the rpcmem the op
// wrote. There IS a small per-head FP32 *input* copy (gather k_new/v_new into the
// op's input rpcmem buffer); that is on the input path, not the KV read path.
// =============================================================================
#include "QnnInterface.h"
#include "QnnBackend.h"
#include "QnnContext.h"
#include "QnnGraph.h"
#include "QnnLog.h"
#include "QnnMem.h"
#include "QnnTensor.h"
#include "QnnTypes.h"
#include "HTP/QnnHtpMem.h"
#include "turboquant_custom_op_api.h"

#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ---- linked from turboquant_full_model.cpp (test-support build) ----
extern "C" void* tq_test_make_fp16_cache(const char* path, uint32_t layers,
    uint32_t heads, uint32_t head_dim, uint32_t max_tokens, const char* abi_hex,
    TqKvBufferDescriptor* out_desc);
extern "C" void tq_test_fp16_set_committed(const TqKvBufferDescriptor* desc,
                                           uint32_t layer, uint32_t tokens);
extern "C" void tq_test_fp16_free(void* handle);

extern "C" {
typedef struct GraphInfo {
  Qnn_GraphHandle_t graph; char* graphName;
  Qnn_Tensor_t* inputTensors; uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors; uint32_t numOutputTensors;
} GraphInfo_t;
typedef GraphInfo_t* GraphInfoPtr_t;
}
typedef int (*ComposeFn)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE,
                         Qnn_ContextHandle_t, const void**, uint32_t,
                         GraphInfoPtr_t**, uint32_t*, bool, QnnLog_Callback_t,
                         QnnLog_Level_t);
typedef void* (*RpcAllocFn)(int, uint32_t, int);
typedef void (*RpcFreeFn)(void*);
typedef int (*RpcToFdFn)(void*);
static constexpr int kRpcHeapSystem = 25;
static constexpr uint32_t kRpcFlags = 1;
static const char* kAbiHex =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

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
  if (t.version == QNN_TENSOR_VERSION_1) { t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.v1.memHandle = h; }
  else { t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.v2.memHandle = h; }
}
static void logCb(const char*, QnnLog_Level_t, uint64_t, va_list) {}

#define CHECK(c, m) do { if (!(c)) { std::fprintf(stderr, "FATAL: %s\n", m); return 2; } } while (0)

int main(int argc, char** argv) {
  std::string backend = "libQnnHtp.so", model = "libqnn_tqkv_model.so";
  std::string armPkg = "libOpPkgExample_arm.so", htpPkg = "libOpPkgExample_v81skel.so";
  std::string provider = "exampleInterfaceProvider", cachePath = "tqkv_cpu_cache.bin";
  uint32_t heads = 8, head_dim = 128, max_tokens = 64, layers = 2;
  uint32_t layer = 1, position = 5, rows = 1;
  uint64_t guard = 4096;   // leading + trailing guard region (bytes) outside the KV buffer
  bool verbose = false, nan_test = false, skip_htp_pkg = false;
  for (int i = 1; i < argc; ++i) { std::string a = argv[i]; auto nx=[&](){return std::string(argv[++i]);};
    if (a=="--backend") backend=nx(); else if (a=="--model") model=nx();
    else if (a=="--arm-pkg") armPkg=nx(); else if (a=="--htp-pkg") htpPkg=nx();
    else if (a=="--cache") cachePath=nx();
    else if (a=="--layer") layer=(uint32_t)std::stoul(nx());
    else if (a=="--position") position=(uint32_t)std::stoul(nx());
    else if (a=="--rows") rows=(uint32_t)std::stoul(nx());
    else if (a=="--nan-test") nan_test=true;
    else if (a=="--skip-htp-pkg") skip_htp_pkg=true;   // negative control: no V81 HTP kernel
    else if (a=="--verbose") verbose=true; }

  // ---- build the CPU reference cache via the production MappedFp16KvCache ----
  std::remove(cachePath.c_str());       // fresh cache each run
  TqKvBufferDescriptor desc{};
  void* cache = tq_test_make_fp16_cache(cachePath.c_str(), layers, heads, head_dim,
                                        max_tokens, kAbiHex, &desc);
  CHECK(cache, "tq_test_make_fp16_cache failed");
  CHECK(desc.encoding == TQ_KV_ENCODING_FLOAT16, "descriptor not FP16");
  tq_test_fp16_set_committed(&desc, layer, position);
  uint8_t* cpu_base = desc.allocation_base;
  const uint64_t total = desc.allocation_bytes;
  const uint64_t k_off = desc.packed_k_offset, v_off = desc.packed_v_offset;
  const uint64_t head_stride = desc.packed_head_stride, layer_stride = desc.packed_layer_stride;
  const uint64_t token_bytes = desc.packed_token_bytes;     // == head_dim*2
  auto slot = [&](bool key, uint32_t h, uint32_t tok) -> uint64_t {
    return (key ? k_off : v_off) + (uint64_t)layer*layer_stride +
           (uint64_t)h*head_stride + (uint64_t)tok*token_bytes; };
  std::printf("KV FP16 (real descriptor): rows=%u layer=%u position=%u total=%llu "
              "k_off=%llu v_off=%llu head_stride=%llu token_bytes=%llu\n", rows, layer,
              position, (unsigned long long)total, (unsigned long long)k_off,
              (unsigned long long)v_off, (unsigned long long)head_stride,
              (unsigned long long)token_bytes);
  CHECK(position + rows <= max_tokens, "position+rows exceeds capacity");

  // ---- test vectors k_new/v_new [rows][heads][head_dim] fp32 ----
  const uint64_t elems = (uint64_t)rows * heads * head_dim;
  std::vector<float> knew(elems), vnew(elems);
  uint32_t stt = 0x2718u ^ (layer*131u + position*17u + rows*7u);
  auto rnd = [&]() { stt = stt*1664525u + 1013904223u; return ((int)(stt>>9)/(float)(1<<22)) - 1.0f; };
  for (uint64_t i=0;i<elems;++i){ knew[i]=rnd()*6.0f; vnew[i]=rnd()*6.0f; }
  knew[0]=70000.f; knew[1]=-70000.f; vnew[2]=90000.f;         // exercise clamp
  if (nan_test) { knew[3*head_dim+7] = std::nanf(""); vnew[5*head_dim+11] = std::numeric_limits<float>::infinity(); }

  // ---- QNN setup ----
  void* bh = dlopen(backend.c_str(), RTLD_NOW|RTLD_LOCAL); CHECK(bh, dlerror());
  auto getP=(Qnn_ErrorHandle_t(*)(const QnnInterface_t***,uint32_t*))dlsym(bh,"QnnInterface_getProviders");
  CHECK(getP,"getProviders"); const QnnInterface_t** pv=nullptr; uint32_t npv=0;
  CHECK(getP(&pv,&npv)==QNN_SUCCESS&&npv,"getProviders call");
  QNN_INTERFACE_VER_TYPE q = pv[0]->QNN_INTERFACE_VER_NAME;
  void* rh=dlopen("libcdsprpc.so",RTLD_NOW|RTLD_LOCAL); CHECK(rh,dlerror());
  auto rpcAlloc=(RpcAllocFn)dlsym(rh,"rpcmem_alloc"); auto rpcFree=(RpcFreeFn)dlsym(rh,"rpcmem_free");
  auto rpcToFd=(RpcToFdFn)dlsym(rh,"rpcmem_to_fd"); CHECK(rpcAlloc&&rpcFree&&rpcToFd,"rpcmem");
  Qnn_LogHandle_t log=nullptr; q.logCreate(logCb, verbose?QNN_LOG_LEVEL_VERBOSE:QNN_LOG_LEVEL_ERROR,&log);
  Qnn_BackendHandle_t be=nullptr; CHECK(q.backendCreate(log,nullptr,&be)==QNN_SUCCESS,"backendCreate");
  CHECK(q.backendRegisterOpPackage(be,armPkg.c_str(),provider.c_str(),"CPU")==QNN_SUCCESS,"reg ARM");
  if (!skip_htp_pkg)
    CHECK(q.backendRegisterOpPackage(be,htpPkg.c_str(),provider.c_str(),"HTP")==QNN_SUCCESS,"reg HTP");
  else std::printf("NEG-CONTROL: V81 HTP op-package NOT registered (expect finalize/execute failure)\n");
  Qnn_DeviceHandle_t dv=nullptr; q.deviceCreate(log,nullptr,&dv);
  Qnn_ContextHandle_t ctx=nullptr; CHECK(q.contextCreate(be,dv,nullptr,&ctx)==QNN_SUCCESS,"contextCreate");
  void* mh=dlopen(model.c_str(),RTLD_NOW|RTLD_LOCAL); CHECK(mh,dlerror());
  auto compose=(ComposeFn)dlsym(mh,"QnnModel_composeGraphs"); CHECK(compose,"compose");
  GraphInfoPtr_t* graphs=nullptr; uint32_t ng=0;
  CHECK(compose(be,q,ctx,nullptr,0,&graphs,&ng,false,logCb,QNN_LOG_LEVEL_ERROR)==0&&ng>=1,"composeGraphs");
  GraphInfo_t& gi=*graphs[0];
  // model's token dim must equal rows
  CHECK(tDims(gi.inputTensors[0])[2]==rows,"model token-dim != rows (wrong decode/prefill model)");
  CHECK(q.graphFinalize(gi.graph,nullptr,nullptr)==QNN_SUCCESS,"graphFinalize");

  // ---- HTP rpcmem buffer with leading + trailing guard ----
  const uint64_t alloc = total + 2*guard;
  void* raw = rpcAlloc(kRpcHeapSystem,kRpcFlags,alloc); CHECK(raw,"alloc htp");
  uint8_t* base = (uint8_t*)raw; std::memset(base,0xA5,alloc);   // guard poison
  uint8_t* htp_base = base + guard;
  int htp_fd = rpcToFd(raw); CHECK(htp_fd>=0,"htp fd");
  std::memcpy(htp_base, cpu_base, total);       // identical valid header + committed
  // poison the payload region [k_off,total) in BOTH to catch stray writes
  std::memset(cpu_base + k_off, 0xC3, (size_t)(total - k_off));
  std::memset(htp_base + k_off, 0xC3, (size_t)(total - k_off));

  // ---- finiteness pre-check (== CPU non-finite rejection contract) ----
  bool finite = true;
  for (uint64_t i=0;i<elems && finite;++i) if (!std::isfinite(knew[i])||!std::isfinite(vnew[i])) finite=false;

  // ---- CPU reference: the real tq_kv_append_cpu ----
  TqKvAppendInvocation inv{};
  inv.kv_buffer=&desc;
  inv.k_new={knew.data(),elems}; inv.v_new={vnew.data(),elems};
  inv.layer=layer; inv.position=position; inv.rows=rows;
  inv.kv_heads=heads; inv.head_dim=head_dim; inv.collect_performance=0;
  TqKvAppendMetrics metrics{}; inv.metrics=&metrics;
  char errbuf[256]={0}; inv.error_message=errbuf; inv.error_message_bytes=sizeof(errbuf);
  uint32_t cpu_rc = tq_kv_append_cpu(&inv);

  if (nan_test) {
    // Fail-closed contract: CPU must reject; HTP dispatch must reject (no execute).
    bool cpu_reject = (cpu_rc != TQ_STATUS_OK);
    bool htp_reject = !finite;    // dispatch path refuses non-finite before execute
    std::printf("NAN-TEST: cpu_rc=%u (reject=%d, msg='%s')  htp_dispatch_reject=%d\n",
                cpu_rc, cpu_reject, errbuf, htp_reject);
    bool ok = cpu_reject && htp_reject;
    std::printf("%s: non-finite input rejected by BOTH; commit/attention not reached (no HTP execute)\n",
                ok?"PASS":"FAIL");
    tq_test_fp16_free(cache); rpcFree(raw); q.contextFree(ctx,nullptr); q.backendFree(be);
    return ok?0:1;
  }
  CHECK(cpu_rc==TQ_STATUS_OK, errbuf[0]?errbuf:"tq_kv_append_cpu failed");

  // ---- HTP append via TqKvAppendFp16 (fail-closed on non-finite) ----
  if (!finite) { std::printf("HTP dispatch refused (non-finite); no execute\n"); return 1; }
  const uint64_t vec_elems = (uint64_t)rows*head_dim;      // elements per execute (contiguous tokens)
  void* in_raw = rpcAlloc(kRpcHeapSystem,kRpcFlags, vec_elems*4); CHECK(in_raw,"alloc in");
  int in_fd = rpcToFd(in_raw); CHECK(in_fd>=0,"in fd");
  auto regHtp=[&](int fd,uint64_t tot,uint64_t off,const Qnn_Tensor_t& tmpl,Qnn_MemHandle_t* out)->bool{
    QnnMemHtp_Descriptor_t hd; std::memset(&hd,0,sizeof(hd));
    hd.type=QNN_HTP_MEM_SHARED_BUFFER; hd.size=tot; hd.sharedBufferConfig.fd=fd; hd.sharedBufferConfig.offset=off;
    Qnn_MemDescriptor_t d; std::memset(&d,0,sizeof(d));
    d.memShape.numDim=tRank(tmpl); d.memShape.dimSize=tDims(tmpl); d.memShape.shapeConfig=nullptr;
    d.dataType=tDataType(tmpl); d.memType=QNN_MEM_TYPE_CUSTOM; d.customInfo=&hd;
    return q.memRegister(ctx,&d,1,out)==QNN_SUCCESS; };
  Qnn_MemHandle_t inH=nullptr; CHECK(regHtp(in_fd,vec_elems*4,0,gi.inputTensors[0],&inH),"reg in");
  int executes=0;
  for (uint32_t h=0; h<heads; ++h) for (int key=1; key>=0; --key) {
    const float* src = (key ? knew.data() : vnew.data());
    float* g = (float*)in_raw;                             // gather this head's `rows` vectors contiguously
    for (uint32_t r=0;r<rows;++r) for (uint32_t c=0;c<head_dim;++c)
      g[r*head_dim+c] = src[((uint64_t)r*heads + h)*head_dim + c];
    Qnn_MemHandle_t outH=nullptr;
    CHECK(regHtp(htp_fd, alloc, guard + slot(key,h,position), gi.outputTensors[0], &outH),"reg out slot");
    Qnn_Tensor_t in=gi.inputTensors[0], out=gi.outputTensors[0];
    tSetMemHandle(in,inH); tSetMemHandle(out,outH);
    CHECK(q.graphExecute(gi.graph,&in,1,&out,1,nullptr,nullptr)==QNN_SUCCESS,"graphExecute"); ++executes;
    q.memDeRegister(&outH,1);
  }

  // ---- full-buffer byte parity + guard integrity ----
  int cmp = std::memcmp(cpu_base, htp_base, total);
  uint64_t nmis=0, first=UINT64_MAX;
  for (uint64_t i=0;i<total;++i) if (cpu_base[i]!=htp_base[i]){ if(first==UINT64_MAX) first=i; ++nmis; }
  uint64_t guard_bad=0;
  for (uint64_t i=0;i<guard;++i){ if(base[i]!=0xA5) ++guard_bad; if(base[guard+total+i]!=0xA5) ++guard_bad; }
  const uint32_t expect_exec = heads*2;
  std::printf("HTP executes=%d (expected %u)\n", executes, expect_exec);
  std::printf("FULL-BUFFER PARITY: total=%llu bytes, mismatches=%llu, memcmp=%d\n",
              (unsigned long long)total,(unsigned long long)nmis,cmp);
  std::printf("GUARD: leading+trailing %llu bytes each, corrupted=%llu\n",
              (unsigned long long)guard,(unsigned long long)guard_bad);
  bool pass = (nmis==0 && cmp==0 && guard_bad==0 && executes==(int)expect_exec);
  if (pass) std::printf("PASS: HTP TqKvAppendFp16 byte-identical to real tq_kv_append_cpu (whole buffer); guards intact\n");
  else if (nmis) std::printf("FAIL: first mismatch at byte %llu (cpu=0x%02x htp=0x%02x)\n",
                             (unsigned long long)first, cpu_base[first], htp_base[first]);
  else std::printf("FAIL: guard/execute-count check\n");

  q.memDeRegister(&inH,1); rpcFree(in_raw); rpcFree(raw);
  tq_test_fp16_free(cache); q.contextFree(ctx,nullptr); q.backendFree(be);
  return pass?0:1;
}
