"""Execute actual scalar kernel sources with a tiny host-only QHPI test shim.

This tests math reuse and mutation bounds, not HTP alias placement: the latter
still requires the device's serialized-graph prefix/tail canary.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]

QHPI_SHIM = r"""
#pragma once
#include <cstddef>
#include <cstdint>
using Float16 = _Float16;
struct QHPI_Shape { uint32_t rank; size_t dims[4]; };
struct QHPI_Tensor { void* data; QHPI_Shape shape; };
struct QHPI_RuntimeHandle { uint32_t slices; uint32_t slice; };
inline void* qhpi_tensor_raw_data(const QHPI_Tensor* t) { return t->data; }
inline QHPI_Shape qhpi_tensor_shape(const QHPI_Tensor* t) { return t->shape; }
inline uint32_t qhpi_num_slices(QHPI_RuntimeHandle* r) { return r->slices; }
inline uint32_t qhpi_slice_number(QHPI_RuntimeHandle* r) { return r->slice; }
enum { QHPI_Success=0, QHPI_Float32, QHPI_Float16, QHPI_Int32,
       QHPI_QUInt8, QHPI_QUINT8=QHPI_QUInt8, QHPI_Layout_Flat4,
       QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only, QHPI_MemLoc_DDR_OR_TCM,
       QHPI_RESOURCE_HVX };
struct QHPI_Tensor_Signature_v1 { int dtype, layout, storage, memloc; };
using Kernel = uint32_t (*)(QHPI_RuntimeHandle*, uint32_t, QHPI_Tensor**,
                           uint32_t, const QHPI_Tensor* const*);
struct QHPI_Kernel_v1 {
  const char* function_name; Kernel function; int resources;
  bool source_destructive, multithreaded, variable_inputs, variable_outputs;
  uint32_t min_inputs; QHPI_Tensor_Signature_v1* input_signature;
  uint32_t min_outputs; QHPI_Tensor_Signature_v1* output_signature;
  void* cost_function; uint32_t sync_block_size, precomputed_data_size;
  void* do_precomputation_function; void* function_with_precomputed_data;
};
struct QHPI_OpInfo_v1 {
  const char* name; uint32_t num_kernels; QHPI_Kernel_v1* kernels;
  void* early_rewrite; void* shape_required; void* shape_legalized;
  void* build_tile; void* late_rewrite;
};
inline void qhpi_register_ops_v1(uint32_t, QHPI_OpInfo_v1*, const char*) {}
"""

HARNESS = r"""
#include "tq_tq4_raw_kernels.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
extern "C" uint32_t tqEncodeAppendAttentionTq4Impl(
    QHPI_RuntimeHandle*,uint32_t,QHPI_Tensor**,uint32_t,const QHPI_Tensor*const*);
extern "C" uint32_t tqEncodeAppendAttentionTq4ChunkImpl(
    QHPI_RuntimeHandle*,uint32_t,QHPI_Tensor**,uint32_t,const QHPI_Tensor*const*);
extern "C" uint32_t tqDecodeAttentionTq4ChunkImpl(
    QHPI_RuntimeHandle*,uint32_t,QHPI_Tensor**,uint32_t,const QHPI_Tensor*const*);
extern "C" uint32_t tqKvEncodeAppendAllHeadTq4Impl(
    QHPI_RuntimeHandle*,uint32_t,QHPI_Tensor**,uint32_t,const QHPI_Tensor*const*);
QHPI_Tensor tensor(void* data,size_t a,size_t b,size_t c,size_t d) {
  return {data,{4,{a,b,c,d}}};
}
int main() {
  constexpr int rows=2, qh=16, kh=8, dim=128, cap=8;
  constexpr int packed_stride=cap*dim/2,norm_stride=cap*2;
  constexpr int pk=256,pv=pk+kh*packed_stride,nk=pv+kh*packed_stride;
  constexpr int nv=nk+kh*norm_stride,total=nv+kh*norm_stride+128;
  constexpr int pchunk=rows*dim/2,nchunk=rows*2;
  constexpr int scratch_v=kh*pchunk,scratch_nk=2*kh*pchunk;
  constexpr int scratch_nv=scratch_nk+kh*nchunk,scratch_size=scratch_nv+kh*nchunk;
  std::vector<uint8_t> old(total,0xa5),state=old,scratch(scratch_size,0xa5);
  std::vector<float> query(rows*qh*dim),key(rows*kh*dim),value(key.size());
  std::vector<float> expected(query.size()),context(query.size());
  float signs_in[dim],signs_out[dim],codebook[16];
  for(int i=0;i<dim;++i) {
    signs_in[i]=i%3==0?-1.f:1.f;
    signs_out[i]=i%5==0?-1.f:1.f;
  }
  for(int i=0;i<16;++i) codebook[i]=float(i-7.5f)/16.f;
  const float* transforms[]={signs_in,signs_out,codebook,signs_in,signs_out,codebook};
  int32_t position=0,sequence=rows,selector=-1,local_layer=0;
  QHPI_Tensor q=tensor(query.data(),1,rows,qh,dim);
  QHPI_Tensor k=tensor(key.data(),1,rows,kh,dim),v=tensor(value.data(),1,rows,kh,dim);
  QHPI_Tensor si=tensor(signs_in,1,1,1,dim),ss=tensor(signs_out,1,1,1,dim);
  QHPI_Tensor cb=tensor(codebook,1,1,1,16),p=tensor(&position,1,1,1,1);
  QHPI_Tensor seq=tensor(&sequence,1,1,1,1),sel=tensor(&selector,1,1,1,1);
  QHPI_Tensor zero=tensor(&local_layer,1,1,1,1);
  QHPI_Tensor out=tensor(context.data(),1,rows,qh,dim);
  QHPI_Tensor ref=tensor(expected.data(),1,rows,qh,dim);
  QHPI_Tensor opk=tensor(old.data()+pk,1,kh,cap,dim/2);
  QHPI_Tensor opv=tensor(old.data()+pv,1,kh,cap,dim/2);
  QHPI_Tensor onk=tensor(old.data()+nk,1,kh,cap,1);
  QHPI_Tensor onv=tensor(old.data()+nv,1,kh,cap,1);
  QHPI_Tensor past_k=tensor(state.data()+pk,1,kh,cap,dim/2);
  QHPI_Tensor past_v=tensor(state.data()+pv,1,kh,cap,dim/2);
  QHPI_Tensor past_nk=tensor(state.data()+nk,1,kh,cap,1);
  QHPI_Tensor past_nv=tensor(state.data()+nv,1,kh,cap,1);
  const QHPI_Tensor* inputs[]={&q,&k,&v,&past_k,&past_v,&past_nk,&past_nv,
                             &si,&ss,&cb,&si,&ss,&cb,&p,&seq,&sel};
  QHPI_Tensor current[32];
  QHPI_Tensor* outputs[33];
  for(int i=0;i<32;++i) outputs[i]=&current[i];
  outputs[32]=&out;
  const QHPI_Tensor* split_inputs[46]={&q,&past_k,&past_v,&past_nk,&past_nv,
                                     &si,&ss,&cb,&si,&ss,&cb,&p,&seq,&sel};
  for(int i=0;i<32;++i) split_inputs[14+i]=&current[i];
  const QHPI_Tensor* append_inputs[]={&k,&v,&si,&ss,&cb,&si,&ss,&cb,&p};
  QHPI_Tensor* split_outputs[]={&out};
  auto bind=[&](bool detached) {
    for(int h=0;h<kh;++h) {
      current[h]=tensor(detached?scratch.data()+h*pchunk:
          state.data()+pk+h*packed_stride+position*dim/2,1,1,rows,dim/2);
      current[8+h]=tensor(detached?scratch.data()+scratch_v+h*pchunk:
          state.data()+pv+h*packed_stride+position*dim/2,1,1,rows,dim/2);
      current[16+h]=tensor(detached?scratch.data()+scratch_nk+h*nchunk:
          state.data()+nk+h*norm_stride+position*2,1,1,rows,1);
      current[24+h]=tensor(detached?scratch.data()+scratch_nv+h*nchunk:
          state.data()+nv+h*norm_stride+position*2,1,1,rows,1);
    }
  };
  const QHPI_Tensor* original[]={&q,&k,&v,&si,&ss,&cb,&si,&ss,&cb,&p,&zero,&seq,&sel};
  QHPI_Tensor* original_out[]={&opk,&opv,&onk,&onv,&ref};
#if TQ_ATTN_PROFILE
  {
    QHPI_RuntimeHandle runtime{1,0};
    bind(false);
    std::fill(context.begin(),context.end(),73.f);
    const TqTq4RawGeometry reference_geometry{rows,qh,kh,dim,cap,0,-1};
    assert(tqKvEncodeAppendAllHeadTq4Raw(&runtime,&reference_geometry,transforms,
        key.data(),value.data(),old.data()+pk,old.data()+pv,
        reinterpret_cast<Float16*>(old.data()+nk),
        reinterpret_cast<Float16*>(old.data()+nv))==0);
    assert(tqEncodeAppendAttentionTq4ChunkImpl(&runtime,33,outputs,16,inputs)==1);
    assert(std::memcmp(old.data(),state.data(),total)==0);
    for(float x:context) assert(x==73.f);
    const TqTq4RawGeometry geometry{rows,qh,kh,dim,cap,0,-1};
    float profile[9]={1.f,19200000.f};
    assert(tqDecodeAttentionTq4Raw(&runtime,&geometry,transforms,query.data(),
        state.data()+pk,state.data()+pv,
        reinterpret_cast<const Float16*>(state.data()+nk),
        reinterpret_cast<const Float16*>(state.data()+nv),context.data(),profile,0)==0);
    for(float x:context) assert(x==0.f);
    std::cout<<"CHUNK_STATE_PROFILE_GUARD_PASS\n";
    return 0;
  }
#endif
  for(bool split: {false,true}) {
  for(bool detached: {false,true}) {
    for(uint32_t slices: {1u,2u,6u,8u}) {
      std::fill(old.begin(),old.end(),0xa5);
      std::fill(state.begin(),state.end(),0xa5);
      for(int chunk=0;chunk<2;++chunk) {
        position=chunk*rows;sequence=position+rows;
        bind(detached);
        std::fill(scratch.begin(),scratch.end(),0xa5);
        const auto before=state;
        for(size_t i=0;i<query.size();++i) query[i]=std::sin(float(i+chunk)*0.031f);
        for(size_t i=0;i<key.size();++i) {
          key[i]=std::sin(float(i+chunk)*0.17f);
          value[i]=std::cos(float(i+chunk)*0.13f);
        }
        QHPI_RuntimeHandle runtime{slices,0};
        for(uint32_t slice=0;slice<slices;++slice) {
          runtime.slice=slice;
          const TqTq4RawGeometry reference_geometry{
              rows,qh,kh,dim,cap,static_cast<uint32_t>(position),-1};
          assert(tqKvEncodeAppendAllHeadTq4Raw(&runtime,&reference_geometry,transforms,
              key.data(),value.data(),old.data()+pk,old.data()+pv,
              reinterpret_cast<Float16*>(old.data()+nk),
              reinterpret_cast<Float16*>(old.data()+nv))==0);
          assert(tqDecodeAttentionTq4Raw(&runtime,&reference_geometry,transforms,
              query.data(),old.data()+pk,old.data()+pv,
              reinterpret_cast<const Float16*>(old.data()+nk),
              reinterpret_cast<const Float16*>(old.data()+nv),expected.data(),nullptr,0)==0);
          if(!split) assert(tqEncodeAppendAttentionTq4ChunkImpl(&runtime,33,outputs,16,inputs)==0);
        }
        if(split) {
          // QNN may independently choose thread counts for the two ops.
          QHPI_RuntimeHandle encoder{3,0};
          for(uint32_t slice=0;slice<3;++slice) {
            encoder.slice=slice;
            assert(tqKvEncodeAppendAllHeadTq4Impl(&encoder,32,outputs,9,append_inputs)==0);
          }
          for(uint32_t slice=0;slice<slices;++slice) {
            runtime.slice=slice;
            assert(tqDecodeAttentionTq4ChunkImpl(&runtime,1,split_outputs,46,split_inputs)==0);
          }
        }
        // Check context BEFORE simulating any QNN output materialization.
        assert(std::memcmp(expected.data(),context.data(),context.size()*sizeof(float))==0);
        for(float x:context) assert(std::isfinite(x));
        if(detached) {
          assert(state==before);  // kernel did not mutate any graph input
          for(int h=0;h<kh;++h) {
            // Test-only simulation of QNN's output delivery, never host runtime code.
            std::memcpy(state.data()+pk+h*packed_stride+position*dim/2,current[h].data,pchunk);
            std::memcpy(state.data()+pv+h*packed_stride+position*dim/2,current[8+h].data,pchunk);
            std::memcpy(state.data()+nk+h*norm_stride+position*2,current[16+h].data,nchunk);
            std::memcpy(state.data()+nv+h*norm_stride+position*2,current[24+h].data,nchunk);
          }
        }
        assert(std::memcmp(old.data(),state.data(),total)==0);
      }
    }
  }
  }
  QHPI_RuntimeHandle runtime{1,0};
  bind(true);
  const auto initial=state,initial_scratch=scratch;
  const auto initial_context=context;
  auto fail=[&]() {
    assert(tqEncodeAppendAttentionTq4ChunkImpl(&runtime,33,outputs,16,inputs)==1);
    assert(state==initial && scratch==initial_scratch && context==initial_context);
  };
  sequence--;fail();sequence++;
  selector=0;fail();selector=-1;
  position=-1;fail();position=rows;
  sequence=cap+1;fail();sequence=2*rows;
  k.shape.dims[2]++;fail();k.shape.dims[2]--;
  past_k.shape.dims[3]++;fail();past_k.shape.dims[3]--;
  current[31].shape.dims[2]++;fail();current[31].shape.dims[2]--;
  out.shape.dims[3]++;fail();out.shape.dims[3]--;
  void* saved=current[31].data;current[31].data=nullptr;fail();current[31].data=saved;
  cb.shape.dims[3]--;fail();cb.shape.dims[3]++;
  auto split_fail=[&]() {
    assert(tqDecodeAttentionTq4ChunkImpl(&runtime,1,split_outputs,46,split_inputs)==1);
    assert(state==initial && scratch==initial_scratch && context==initial_context);
  };
  sequence--;split_fail();sequence++;
  selector=0;split_fail();selector=-1;
  position=-1;split_fail();position=rows;
  sequence=cap+1;split_fail();sequence=2*rows;
  past_k.shape.dims[3]++;split_fail();past_k.shape.dims[3]--;
  current[31].shape.dims[2]++;split_fail();current[31].shape.dims[2]--;
  out.shape.dims[3]++;split_fail();out.shape.dims[3]--;
  saved=current[31].data;current[31].data=nullptr;split_fail();current[31].data=saved;
  cb.shape.dims[3]--;split_fail();cb.shape.dims[3]++;
  assert(tqDecodeAttentionTq4ChunkImpl(&runtime,1,split_outputs,45,split_inputs)==1);
  assert(tqDecodeAttentionTq4ChunkImpl(&runtime,0,split_outputs,46,split_inputs)==1);
  std::cout<<"SPLIT_STATE_SCALAR_PARITY_PASS chunks=2 slices=1,2,6,8 encode_slices=3 negatives=11\n";
  std::cout<<"CHUNK_STATE_SCALAR_PARITY_PASS chunks=2 slices=1,2 alias=direct,detached negatives=10\n";
}
"""


@pytest.mark.parametrize("profiled", [False, True])
@pytest.mark.parametrize("ddr_only", [False, True])
def test_raw_state_matches_original_math_and_preserves_allocation(
    tmp_path: Path, profiled: bool, ddr_only: bool,
) -> None:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++ compiler is needed for the scalar kernel contract test")
    headers = tmp_path / "HTP" / "core"
    headers.mkdir(parents=True)
    (headers / "qhpi.h").write_text(QHPI_SHIM)
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (tmp_path / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    harness = tmp_path / "harness.cpp"
    harness.write_text(HARNESS)
    binary = tmp_path / "kernel_test"
    sources = ["tq_kv_encode_append_allhead_op.cpp", "tq_decode_attention_fused_op.cpp",
               "tq_encode_append_attention_fused_op.cpp", "tq_encode_append_attention_state_op.cpp"]
    built = subprocess.run(
        [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
         f"-DTQ_ATTN_PROFILE={int(profiled)}",
         f"-DTQ_EA_DDR_ONLY={int(ddr_only)}", "-DPREPARE_DISABLED",
         '-DTHIS_PKG_NAME_STR="test"', "-I", str(tmp_path), "-I", str(ROOT / "device"),
         *(str(ROOT / "device" / source) for source in sources), str(harness),
         "-o", str(binary)], capture_output=True, text=True,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    expected = "CHUNK_STATE_PROFILE_GUARD_PASS" if profiled else "CHUNK_STATE_SCALAR_PARITY_PASS"
    assert expected in run.stdout
