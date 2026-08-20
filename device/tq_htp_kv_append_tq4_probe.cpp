// =============================================================================
// Phase-3C parity harness: full-buffer CPU vs HTP byte parity for tq4-lm-wht.
//
// Reference is the ACTUAL production kernel tq_kv_append_cpu (encoding
// TQ_KV_ENCODING_TURBOQUANT4), linked from
// device/runtime/turboquant_full_model.cpp built
// with -DTQ_KV_APPEND_NO_MAIN -DTQ_KV_APPEND_TEST_SUPPORT; the cache is built by
// the production MappedKvCache via tq_test_make_tq4_cache (no re-implemented
// reference). For a chosen (rows=M, layer, position, category) it appends the
// same K/V two ways and byte-compares the WHOLE KV allocation (packed 4-bit
// indices AND FP16 norm metadata), checks leading/trailing guards, and (--nan-
// test) the non-finite fail-closed contract.
//
//   HTP: examples.OpPackage::TqKvAppendTq4, one execute per (head,K|V), writing
//        the packed slot AND the FP16 norm slot in place via two QnnMemHtp
//        shared-buffer memhandles at their offsets (no staging copy).
//
// Staging-copy accounting: no KV-output staging, no full-cache copy, no HTP->CPU
// copy; there IS a per-head FP32 input copy (gather values into the op input) and
// a one-time FP32 transform copy (signs/codebook into op inputs) -- both input
// path only. Counts are printed as input_copies / input_copy_bytes.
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

extern "C" void* tq_test_make_tq4_cache(const char* path, uint32_t layers,
    uint32_t heads, uint32_t head_dim, uint32_t max_tokens, const char* abi_hex,
    TqKvBufferDescriptor* out_desc);
extern "C" void tq_test_fp16_set_committed(const TqKvBufferDescriptor* desc,
                                           uint32_t layer, uint32_t tokens);
extern "C" void tq_test_tq4_free(void* handle);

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
                         GraphInfoPtr_t**, uint32_t*, bool, QnnLog_Callback_t, QnnLog_Level_t);
typedef void* (*RpcAllocFn)(int, uint32_t, int);
typedef void (*RpcFreeFn)(void*);
typedef int (*RpcToFdFn)(void*);
static constexpr int kRpcHeapSystem = 25;
static constexpr uint32_t kRpcFlags = 1;
static const char* kAbiHex =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

static Qnn_DataType_t tDataType(const Qnn_Tensor_t& t){return t.version==QNN_TENSOR_VERSION_1?t.v1.dataType:t.v2.dataType;}
static uint32_t tRank(const Qnn_Tensor_t& t){return t.version==QNN_TENSOR_VERSION_1?t.v1.rank:t.v2.rank;}
static uint32_t* tDims(const Qnn_Tensor_t& t){return t.version==QNN_TENSOR_VERSION_1?t.v1.dimensions:t.v2.dimensions;}
static void tSetMemHandle(Qnn_Tensor_t& t, Qnn_MemHandle_t h){
  if(t.version==QNN_TENSOR_VERSION_1){t.v1.memType=QNN_TENSORMEMTYPE_MEMHANDLE;t.v1.memHandle=h;}
  else{t.v2.memType=QNN_TENSORMEMTYPE_MEMHANDLE;t.v2.memHandle=h;}}
static void logCb(const char*, QnnLog_Level_t, uint64_t, va_list) {}
#define CHECK(c,m) do{ if(!(c)){ std::fprintf(stderr,"FATAL: %s\n",m); return 2; } }while(0)

int main(int argc, char** argv) {
  std::string backend="libQnnHtp.so", model="libqnn_tq4_decode.so";
  std::string armPkg="libOpPkgExample_arm.so", htpPkg="libOpPkgExample_v81skel.so";
  std::string provider="exampleInterfaceProvider", cachePath="tq4_cpu_cache.bin", category="random";
  uint32_t heads=8, D=128, max_tokens=64, layers=2, layer=1, position=5, rows=1;
  uint64_t guard=4096; bool verbose=false, nan_test=false, skip_htp_pkg=false;
  for (int i=1;i<argc;++i){ std::string a=argv[i]; auto nx=[&](){return std::string(argv[++i]);};
    if(a=="--backend")backend=nx(); else if(a=="--model")model=nx();
    else if(a=="--arm-pkg")armPkg=nx(); else if(a=="--htp-pkg")htpPkg=nx();
    else if(a=="--cache")cachePath=nx(); else if(a=="--category")category=nx();
    else if(a=="--layer")layer=(uint32_t)std::stoul(nx()); else if(a=="--position")position=(uint32_t)std::stoul(nx());
    else if(a=="--rows")rows=(uint32_t)std::stoul(nx()); else if(a=="--nan-test")nan_test=true;
    else if(a=="--skip-htp-pkg")skip_htp_pkg=true; else if(a=="--verbose")verbose=true; }

  // ---- transforms (deterministic, valid: signs +/-1, codebook 16 sorted) ----
  std::vector<float> siK(D), soK(D), siV(D), soV(D), cbK(16), cbV(16);
  auto sign=[&](uint32_t x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; return (x&1u)?1.0f:-1.0f; };
  for(uint32_t i=0;i<D;++i){ siK[i]=sign(i*2+1); soK[i]=sign(i*2+7); siV[i]=sign(i*3+5); soV[i]=sign(i*3+11); }
  // codebook: 16 sorted values spanning the unit-vector channel range
  for(int j=0;j<16;++j){ float t=(j-7.5f)/7.5f; cbK[j]=t*0.9f; cbV[j]=t*0.75f + 0.02f*t*t*t; }
  for(int j=1;j<16;++j){ if(cbK[j]<=cbK[j-1])cbK[j]=cbK[j-1]+1e-4f; if(cbV[j]<=cbV[j-1])cbV[j]=cbV[j-1]+1e-4f; }

  // ---- build the CPU reference tq4 cache ----
  std::remove(cachePath.c_str());
  TqKvBufferDescriptor desc{};
  void* cache=tq_test_make_tq4_cache(cachePath.c_str(),layers,heads,D,max_tokens,kAbiHex,&desc);
  CHECK(cache,"tq_test_make_tq4_cache failed");
  CHECK(desc.encoding==TQ_KV_ENCODING_TURBOQUANT4,"descriptor not tq4");
  tq_test_fp16_set_committed(&desc,layer,position);
  uint8_t* cpu_base=desc.allocation_base; const uint64_t total=desc.allocation_bytes;
  auto pslot=[&](bool key,uint32_t h,uint32_t tok){ return (key?desc.packed_k_offset:desc.packed_v_offset)
    +(uint64_t)layer*desc.packed_layer_stride+(uint64_t)h*desc.packed_head_stride+(uint64_t)tok*desc.packed_token_bytes; };
  auto mslot=[&](bool key,uint32_t h,uint32_t tok){ return (key?desc.k_metadata_offset:desc.v_metadata_offset)
    +(uint64_t)layer*desc.metadata_layer_stride+(uint64_t)h*desc.metadata_head_stride+(uint64_t)tok*desc.metadata_token_bytes; };
  std::printf("tq4 (real descriptor): cat=%s rows=%u layer=%u pos=%u total=%llu pk=%llu pv=%llu "
    "kmeta=%llu vmeta=%llu ptok=%u mtok=%u\n", category.c_str(), rows, layer, position,
    (unsigned long long)total,(unsigned long long)desc.packed_k_offset,(unsigned long long)desc.packed_v_offset,
    (unsigned long long)desc.k_metadata_offset,(unsigned long long)desc.v_metadata_offset,
    desc.packed_token_bytes, desc.metadata_token_bytes);
  CHECK(position+rows<=max_tokens,"position+rows exceeds capacity");

  // ---- test vectors [rows][heads][D] by category ----
  const uint64_t elems=(uint64_t)rows*heads*D;
  std::vector<float> knew(elems,0.f), vnew(elems,0.f);
  uint32_t stt=0x51edu ^ (layer*131u+position*17u+rows*7u+(uint32_t)category.size()*101u);
  auto rnd=[&](){ stt=stt*1664525u+1013904223u; return ((int)(stt>>9)/(float)(1<<22))-1.0f; };
  auto fill=[&](std::vector<float>& x){
    for(uint64_t i=0;i<elems;++i){
      if(category=="zero") x[i]=0.f;
      else if(category=="impulse") x[i]=((i%D)==0)?3.5f:0.f;
      else if(category=="outlier") x[i]=(rnd()>0.9f)?rnd()*800.f:rnd()*0.5f;
      else x[i]=rnd()*6.0f;                                   // random
    }
  };
  fill(knew); fill(vnew);
  if(category=="boundary"){
    // craft rotated ~ boundary values: with these signs it is not exactly the
    // involution, but it drives many channels close to boundaries; byte-exactness
    // is the real check (CPU and HTP see identical values).
    for(uint64_t t=0;t<(uint64_t)rows*heads;++t) for(uint32_t c=0;c<D;++c){
      knew[t*D+c]=cbK[(c)%16]*2.0f + ((c&1)?1e-4f:-1e-4f);
      vnew[t*D+c]=cbV[(c)%16]*2.0f;
    }
  }
  if(nan_test){ knew[3*D+7]=std::nanf(""); vnew[5*D+11]=std::numeric_limits<float>::infinity(); }

  // ---- QNN setup ----
  void* bh=dlopen(backend.c_str(),RTLD_NOW|RTLD_LOCAL); CHECK(bh,dlerror());
  auto getP=(Qnn_ErrorHandle_t(*)(const QnnInterface_t***,uint32_t*))dlsym(bh,"QnnInterface_getProviders");
  CHECK(getP,"getProviders"); const QnnInterface_t** pv=nullptr; uint32_t npv=0;
  CHECK(getP(&pv,&npv)==QNN_SUCCESS&&npv,"getProviders call");
  QNN_INTERFACE_VER_TYPE q=pv[0]->QNN_INTERFACE_VER_NAME;
  void* rh=dlopen("libcdsprpc.so",RTLD_NOW|RTLD_LOCAL); CHECK(rh,dlerror());
  auto rpcAlloc=(RpcAllocFn)dlsym(rh,"rpcmem_alloc"); auto rpcFree=(RpcFreeFn)dlsym(rh,"rpcmem_free");
  auto rpcToFd=(RpcToFdFn)dlsym(rh,"rpcmem_to_fd"); CHECK(rpcAlloc&&rpcFree&&rpcToFd,"rpcmem");
  Qnn_LogHandle_t log=nullptr; q.logCreate(logCb,verbose?QNN_LOG_LEVEL_VERBOSE:QNN_LOG_LEVEL_ERROR,&log);
  Qnn_BackendHandle_t be=nullptr; CHECK(q.backendCreate(log,nullptr,&be)==QNN_SUCCESS,"backendCreate");
  CHECK(q.backendRegisterOpPackage(be,armPkg.c_str(),provider.c_str(),"CPU")==QNN_SUCCESS,"reg ARM");
  if(!skip_htp_pkg) CHECK(q.backendRegisterOpPackage(be,htpPkg.c_str(),provider.c_str(),"HTP")==QNN_SUCCESS,"reg HTP");
  else std::printf("NEG-CONTROL: V81 HTP op-package NOT registered\n");
  Qnn_DeviceHandle_t dv=nullptr; q.deviceCreate(log,nullptr,&dv);
  Qnn_ContextHandle_t ctx=nullptr; CHECK(q.contextCreate(be,dv,nullptr,&ctx)==QNN_SUCCESS,"contextCreate");
  void* mh=dlopen(model.c_str(),RTLD_NOW|RTLD_LOCAL); CHECK(mh,dlerror());
  auto compose=(ComposeFn)dlsym(mh,"QnnModel_composeGraphs"); CHECK(compose,"compose");
  GraphInfoPtr_t* graphs=nullptr; uint32_t ng=0;
  CHECK(compose(be,q,ctx,nullptr,0,&graphs,&ng,false,logCb,QNN_LOG_LEVEL_ERROR)==0&&ng>=1,"composeGraphs");
  GraphInfo_t& gi=*graphs[0];
  CHECK(gi.numInputTensors==4&&gi.numOutputTensors==2,"expected 4 in / 2 out");
  CHECK(tDims(gi.inputTensors[0])[2]==rows,"model rows mismatch");
  CHECK(q.graphFinalize(gi.graph,nullptr,nullptr)==QNN_SUCCESS,"graphFinalize");

  // ---- HTP KV buffer with guard; mirror CPU init; poison payload+metadata ----
  const uint64_t alloc=total+2*guard;
  void* raw=rpcAlloc(kRpcHeapSystem,kRpcFlags,alloc); CHECK(raw,"alloc htp");
  uint8_t* base=(uint8_t*)raw; std::memset(base,0xA5,alloc);
  uint8_t* htp_base=base+guard; int htp_fd=rpcToFd(raw); CHECK(htp_fd>=0,"htp fd");
  std::memcpy(htp_base,cpu_base,total);
  const uint64_t poff=desc.packed_k_offset;                    // payload begins at packed K plane
  std::memset(cpu_base+poff,0xC3,(size_t)(total-poff));
  std::memset(htp_base+poff,0xC3,(size_t)(total-poff));

  // ---- finiteness pre-check (fail-closed dispatch, == CPU non-finite reject) ----
  bool finite=true;
  for(uint64_t i=0;i<elems&&finite;++i) if(!std::isfinite(knew[i])||!std::isfinite(vnew[i])) finite=false;

  // ---- CPU reference: real tq_kv_append_cpu with tq4 transforms ----
  TqKvAppendInvocation inv{};
  inv.kv_buffer=&desc; inv.k_new={knew.data(),elems}; inv.v_new={vnew.data(),elems};
  inv.k_transform={siK.data(),soK.data(),D,cbK.data(),16};
  inv.v_transform={siV.data(),soV.data(),D,cbV.data(),16};
  inv.layer=layer; inv.position=position; inv.rows=rows; inv.kv_heads=heads; inv.head_dim=D; inv.collect_performance=0;
  TqKvAppendMetrics metrics{}; inv.metrics=&metrics;
  char errbuf[256]={0}; inv.error_message=errbuf; inv.error_message_bytes=sizeof(errbuf);
  uint32_t cpu_rc=tq_kv_append_cpu(&inv);

  if(nan_test){
    bool cpu_reject=(cpu_rc!=TQ_STATUS_OK), htp_reject=!finite;
    std::printf("NAN-TEST: cpu_rc=%u (reject=%d, msg='%s') htp_dispatch_reject=%d\n",cpu_rc,cpu_reject,errbuf,htp_reject);
    bool ok=cpu_reject&&htp_reject;
    std::printf("%s: non-finite rejected by BOTH; commit/attention not reached (no HTP execute)\n",ok?"PASS":"FAIL");
    tq_test_tq4_free(cache); rpcFree(raw); q.contextFree(ctx,nullptr); q.backendFree(be);
    return ok?0:1;
  }
  CHECK(cpu_rc==TQ_STATUS_OK, errbuf[0]?errbuf:"tq_kv_append_cpu failed");
  if(!finite){ std::printf("HTP dispatch refused (non-finite); no execute\n"); return 1; }

  // ---- register transform inputs (K + V sets) once ----
  auto regHtp=[&](int fd,uint64_t tot,uint64_t off,const Qnn_Tensor_t& tmpl,Qnn_MemHandle_t* out)->bool{
    QnnMemHtp_Descriptor_t hd; std::memset(&hd,0,sizeof(hd));
    hd.type=QNN_HTP_MEM_SHARED_BUFFER; hd.size=tot; hd.sharedBufferConfig.fd=fd; hd.sharedBufferConfig.offset=off;
    Qnn_MemDescriptor_t d; std::memset(&d,0,sizeof(d));
    d.memShape.numDim=tRank(tmpl); d.memShape.dimSize=tDims(tmpl); d.memShape.shapeConfig=nullptr;
    d.dataType=tDataType(tmpl); d.memType=QNN_MEM_TYPE_CUSTOM; d.customInfo=&hd;
    return q.memRegister(ctx,&d,1,out)==QNN_SUCCESS; };
  uint64_t input_copies=0, input_copy_bytes=0;
  auto mkbuf=[&](const float* src,uint64_t n,const Qnn_Tensor_t& tmpl,Qnn_MemHandle_t* h,void** raw_out)->bool{
    void* b=rpcAlloc(kRpcHeapSystem,kRpcFlags,n*4); if(!b)return false; std::memcpy(b,src,n*4);
    input_copies++; input_copy_bytes+=n*4; *raw_out=b; return regHtp(rpcToFd(b),n*4,0,tmpl,h); };
  Qnn_MemHandle_t hSiK,hSoK,hCbK,hSiV,hSoV,hCbV; void* bSiK; void* bSoK; void* bCbK; void* bSiV; void* bSoV; void* bCbV;
  CHECK(mkbuf(siK.data(),D,gi.inputTensors[1],&hSiK,&bSiK),"reg siK");
  CHECK(mkbuf(soK.data(),D,gi.inputTensors[2],&hSoK,&bSoK),"reg soK");
  CHECK(mkbuf(cbK.data(),16,gi.inputTensors[3],&hCbK,&bCbK),"reg cbK");
  CHECK(mkbuf(siV.data(),D,gi.inputTensors[1],&hSiV,&bSiV),"reg siV");
  CHECK(mkbuf(soV.data(),D,gi.inputTensors[2],&hSoV,&bSoV),"reg soV");
  CHECK(mkbuf(cbV.data(),16,gi.inputTensors[3],&hCbV,&bCbV),"reg cbV");

  // ---- values input buffer (reused) ----
  const uint64_t vlen=(uint64_t)rows*D;
  void* in_raw=rpcAlloc(kRpcHeapSystem,kRpcFlags,vlen*4); CHECK(in_raw,"alloc values");
  int in_fd=rpcToFd(in_raw); Qnn_MemHandle_t hVal=nullptr; CHECK(regHtp(in_fd,vlen*4,0,gi.inputTensors[0],&hVal),"reg values");

  // ---- HTP append: one execute per (head, K|V) ----
  int executes=0;
  for(uint32_t h=0;h<heads;++h) for(int key=1;key>=0;--key){
    const float* src=(key?knew.data():vnew.data());
    float* g=(float*)in_raw;
    for(uint32_t r=0;r<rows;++r) for(uint32_t c=0;c<D;++c) g[r*D+c]=src[((uint64_t)r*heads+h)*D+c];
    input_copies++; input_copy_bytes+=vlen*4;
    Qnn_MemHandle_t hPacked=nullptr,hNorm=nullptr;
    CHECK(regHtp(htp_fd,alloc,guard+pslot(key,h,position),gi.outputTensors[0],&hPacked),"reg packed slot");
    CHECK(regHtp(htp_fd,alloc,guard+mslot(key,h,position),gi.outputTensors[1],&hNorm),"reg norm slot");
    Qnn_Tensor_t in0=gi.inputTensors[0],in1=gi.inputTensors[1],in2=gi.inputTensors[2],in3=gi.inputTensors[3];
    Qnn_Tensor_t o0=gi.outputTensors[0],o1=gi.outputTensors[1];
    tSetMemHandle(in0,hVal);
    tSetMemHandle(in1, key?hSiK:hSiV); tSetMemHandle(in2, key?hSoK:hSoV); tSetMemHandle(in3, key?hCbK:hCbV);
    tSetMemHandle(o0,hPacked); tSetMemHandle(o1,hNorm);
    Qnn_Tensor_t ins[4]={in0,in1,in2,in3}; Qnn_Tensor_t outs[2]={o0,o1};
    CHECK(q.graphExecute(gi.graph,ins,4,outs,2,nullptr,nullptr)==QNN_SUCCESS,"graphExecute"); ++executes;
    q.memDeRegister(&hPacked,1); q.memDeRegister(&hNorm,1);
  }

  // ---- full-buffer byte parity + guards ----
  int cmp=std::memcmp(cpu_base,htp_base,total);
  uint64_t nmis=0, first=UINT64_MAX;
  for(uint64_t i=0;i<total;++i) if(cpu_base[i]!=htp_base[i]){ if(first==UINT64_MAX)first=i; ++nmis; }
  uint64_t guard_bad=0;
  for(uint64_t i=0;i<guard;++i){ if(base[i]!=0xA5)++guard_bad; if(base[guard+total+i]!=0xA5)++guard_bad; }
  const uint32_t expect_exec=heads*2;
  std::printf("HTP executes=%d (expected %u); input_copies=%llu input_copy_bytes=%llu\n",
    executes,expect_exec,(unsigned long long)input_copies,(unsigned long long)input_copy_bytes);
  std::printf("FULL-BUFFER PARITY: total=%llu bytes, mismatches=%llu, memcmp=%d\n",
    (unsigned long long)total,(unsigned long long)nmis,cmp);
  std::printf("GUARD: leading+trailing %llu bytes each, corrupted=%llu\n",(unsigned long long)guard,(unsigned long long)guard_bad);
  bool pass=(nmis==0&&cmp==0&&guard_bad==0&&executes==(int)expect_exec);
  if(pass) std::printf("PASS: HTP TqKvAppendTq4 byte-identical to real tq_kv_append_cpu (packed+norm, whole buffer); guards intact\n");
  else if(nmis){
    // isolate: which plane + head/token/channel
    std::printf("FAIL: first mismatch at byte %llu (cpu=0x%02x htp=0x%02x)\n",(unsigned long long)first,cpu_base[first],htp_base[first]);
    for(uint32_t h=0;h<heads;++h) for(int key=1;key>=0;--key){
      uint64_t po=pslot(key,h,position), mo=mslot(key,h,position);
      if(first>=po&&first<po+(uint64_t)rows*desc.packed_token_bytes){
        uint64_t rel=first-po; std::printf("  -> PACKED %s head=%u token+%llu byte+%llu\n",key?"K":"V",h,
          (unsigned long long)(rel/desc.packed_token_bytes),(unsigned long long)(rel%desc.packed_token_bytes)); }
      if(first>=mo&&first<mo+(uint64_t)rows*desc.metadata_token_bytes){
        std::printf("  -> NORM-META %s head=%u token+%llu\n",key?"K":"V",h,(unsigned long long)((first-mo)/desc.metadata_token_bytes)); }
    }
  } else std::printf("FAIL: guard/execute-count check\n");

  q.memDeRegister(&hVal,1);
  q.memDeRegister(&hSiK,1);q.memDeRegister(&hSoK,1);q.memDeRegister(&hCbK,1);
  q.memDeRegister(&hSiV,1);q.memDeRegister(&hSoV,1);q.memDeRegister(&hCbV,1);
  rpcFree(in_raw);rpcFree(bSiK);rpcFree(bSoK);rpcFree(bCbK);rpcFree(bSiV);rpcFree(bSoV);rpcFree(bCbV);rpcFree(raw);
  tq_test_tq4_free(cache); q.contextFree(ctx,nullptr); q.backendFree(be);
  return pass?0:1;
}
