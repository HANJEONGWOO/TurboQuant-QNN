"""Current-slot append contracts. Host mocks do not establish HTP correctness."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from turboquant_qnn.runtime.qnn_env import QnnEnv
from test_tq4_raw_state import QHPI_SHIM

ROOT = Path(__file__).resolve().parents[1]


def test_layer_append_graph_keeps_one_op_and_only_current_head_outputs() -> None:
    model = (ROOT / "device/tq_htp_kv_encode_append_allhead_model.cpp").read_text()
    op = (ROOT / "device/tq_kv_encode_append_allhead_op.cpp").read_text()
    adapter = (ROOT / "device/tq_kv_append_htp.cpp").read_text()
    assert model.count("model.addNode") == 2  # mutually exclusive compile-time encodings
    assert "output_count = TQ_EA_TQ4 ? 32u : 16u" in model
    assert "1, 1, TQ_EA_ROWS," in model
    assert "{1, 1, TQ_EA_ROWS, 1}" in model
    assert ".min_outputs = 16" in op and ".min_outputs = 32" in op
    assert "num_outputs != 16" in op and "num_outputs != 32" in op
    assert "TqTq4RawCurrent current{}" in op
    assert "nullptr, nullptr, &current" in op
    assert "auto& graph_outputs = current_slot->tensors" in adapter
    assert '"memRegister(all-head packed KV plane) failed"' not in adapter
    assert "kMaxLayerSlotHandles = 65536" in adapter


def test_hardware_probe_checks_later_chunks_before_committing() -> None:
    source = (ROOT / "device/tq_kv_append_layer_slots_probe.cpp").read_text()
    loop = source.split("for (uint32_t chunk = 0; chunk < 2; ++chunk)", 1)[1]
    assert loop.index("tq_kv_append_cpu(&reference)") < loop.index("tq_kv_append_htp(&candidate)")
    assert loop.index("same_allocation(cpu, htp)") < loop.index("tq_test_fp16_set_committed(&cpu")
    assert "after.persistent == prepared.persistent" in loop
    assert "after.transient == 0 && after.staging == 0" in loop
    assert "unprepared slot rejection modified KV" in loop


def test_tq4_slot_outputs_explicitly_remain_flat_and_ddr_during_prepare() -> None:
    source = (ROOT / "device/tq_kv_encode_append_allhead_op.cpp").read_text()
    assert "#define TQ_USE_TENSOR_PROPERTIES 0" in source
    assert "#if TQ_USE_TENSOR_PROPERTIES != 0 && TQ_USE_TENSOR_PROPERTIES != 1" in source
    assert "#if TQ_USE_TENSOR_PROPERTIES && !defined(PREPARE_DISABLED)" in source
    assert "__has_include" not in source
    assert "!defined(__aarch64__)" not in source
    assert 'DefProperties::Op("TqKvEncodeAppendAllHeadTq4")' in source
    assert 'DefProperties::Op("TqKvEncodeAppendAllHeadFp16")' not in source
    assert "properties.num_outputs = 32;" in source
    assert "properties.is_flat.set_at_and_above(0);" in source
    assert "properties.is_main_memory.set_at_and_above(0);" in source
    assert source.index("qhpi_register_ops_v1(2, allhead_ops") < source.index(
        "hnnx::register_tensor_properties"
    )
    assert "QHPI_MemLoc_Unspecified" not in source


@pytest.mark.parametrize("enabled,prepare_disabled", [(0, False), (1, False), (1, True)])
def test_actual_property_registration_keeps_package_and_prepare_scope(
        tmp_path: Path, enabled: int, prepare_disabled: bool) -> None:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host compiler unavailable")
    headers = tmp_path / "HTP/core"
    headers.mkdir(parents=True)
    (headers / "qhpi.h").write_text(QHPI_SHIM.replace(
        "inline void qhpi_register_ops_v1(uint32_t, QHPI_OpInfo_v1*, const char*) {}",
        "void qhpi_register_ops_v1(uint32_t, QHPI_OpInfo_v1*, const char*);",
    ))
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (tmp_path / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    (headers / "tensor_info.h").write_text(r'''
#pragma once
#define THIS_PKG_NAME_STR "sdk_header_collision"
namespace DefProperties {
struct Range { int start = -1; void set_at_and_above(int n) { start = n; } };
struct Op { const char* name; explicit Op(const char* n) : name(n) {} };
struct TensorInfoBuilder {
  const char* package; const char* name; int num_outputs = -1;
  Range is_flat, is_main_memory;
  TensorInfoBuilder(const char* p, Op op) : package(p), name(op.name) {}
};
}
namespace hnnx {
bool register_tensor_properties(const char*, DefProperties::TensorInfoBuilder);
}
''')
    (tmp_path / "properties.cpp").write_text(r'''
#include "tq_kv_encode_append_allhead_op.cpp"
#include <cassert>
#include <cstring>
static unsigned op_registrations = 0, property_registrations = 0;
void qhpi_register_ops_v1(uint32_t count, QHPI_OpInfo_v1* ops, const char* package) {
  assert(count == 2 && property_registrations == 0);
  assert(std::strcmp(package, "test") == 0);
  assert(ops[0].kernels->min_outputs == 16 && ops[1].kernels->min_outputs == 32);
  ++op_registrations;
}
#if TQ_USE_TENSOR_PROPERTIES && !defined(PREPARE_DISABLED)
bool hnnx::register_tensor_properties(const char* package, DefProperties::TensorInfoBuilder p) {
  assert(op_registrations == 1 && property_registrations == 0);
  assert(std::strcmp(package, "test") == 0 && std::strcmp(p.package, "test") == 0);
  assert(std::strcmp(p.name, "TqKvEncodeAppendAllHeadTq4") == 0);
  assert(p.num_outputs == 32 && p.is_flat.start == 0 && p.is_main_memory.start == 0);
  ++property_registrations;
  return true;
}
#endif
int main() {
  assert(std::strcmp(THIS_PKG_NAME_STR, "test") == 0);
  register_tq_kv_encode_append_allhead_ops();
  assert(op_registrations == 1);
#if TQ_USE_TENSOR_PROPERTIES && !defined(PREPARE_DISABLED)
  assert(property_registrations == 1);
#else
  assert(property_registrations == 0);
#endif
}
''')
    binary = tmp_path / "properties"
    command = [compiler, "-std=c++20", "-O0", "-Werror", "-UNDEBUG",
               f"-DTQ_USE_TENSOR_PROPERTIES={enabled}", '-DTHIS_PKG_NAME_STR="test"',
               "-I", str(tmp_path), "-I", str(ROOT / "device"),
               str(tmp_path / "properties.cpp"), "-o", str(binary)]
    if prepare_disabled:
        command.insert(1, "-DPREPARE_DISABLED")
    built = subprocess.run(command, text=True, capture_output=True, timeout=60)
    assert built.returncode == 0, built.stdout + built.stderr
    ran = subprocess.run([str(binary)], text=True, capture_output=True, timeout=10)
    assert ran.returncode == 0, ran.stdout + ran.stderr


@pytest.fixture(scope="module")
def slot_adapter_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    try:
        include = QnnEnv.discover().sdk_root / "include/QNN"
    except FileNotFoundError as error:
        pytest.skip(f"QAIRT headers unavailable: {error}")
    output = tmp_path_factory.mktemp("append-slots") / "adapter"
    built = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-UNDEBUG", "-Wall", "-Wextra",
         "-Werror", "-Wconversion", "-Wshadow", "-I", str(include),
         "-I", str(ROOT / "device"),
         str(ROOT / "tests/fixtures/kv_append_slots_adapter_mock.cpp"),
         "-ldl", "-o", str(output)], text=True, capture_output=True, timeout=120,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    return output


@pytest.mark.parametrize("encoding", ["fp16", "tq4"])
def test_prepared_slots_reject_growth_preserve_history_and_release_handles(
        slot_adapter_binary: Path, encoding: str) -> None:
    completed = subprocess.run([str(slot_adapter_binary), encoding],
                               text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"KV_APPEND_SLOTS_ADAPTER_MOCK PASS mode={encoding}" in completed.stdout


APPEND_HARNESS = r'''
#include "tq_tq4_raw_kernels.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
extern "C" uint32_t tqKvEncodeAppendAllHeadFp16Impl(
    QHPI_RuntimeHandle*,uint32_t,QHPI_Tensor**,uint32_t,const QHPI_Tensor*const*);
extern "C" uint32_t tqKvEncodeAppendAllHeadTq4Impl(
    QHPI_RuntimeHandle*,uint32_t,QHPI_Tensor**,uint32_t,const QHPI_Tensor*const*);
QHPI_Tensor tensor(void* data,size_t a,size_t b,size_t c,size_t d) {
  return {data,{4,{a,b,c,d}}};
}
int main(int argc,char**argv) {
  assert(argc==3);
  const bool tq4=std::string(argv[1])=="tq4";
  const uint32_t rows=static_cast<uint32_t>(std::stoi(argv[2]));
  constexpr uint32_t heads=8,dim=128;
  const uint32_t capacity=rows*3+7;
  const uint32_t width=tq4?64:128,token_bytes=tq4?64:256,norm_bytes=tq4?2:0;
  const uint32_t packed_stride=capacity*token_bytes,norm_stride=capacity*norm_bytes;
  const uint32_t pk=256,pv=pk+heads*packed_stride,nk=pv+heads*packed_stride;
  const uint32_t nv=nk+heads*norm_stride,total=nv+heads*norm_stride+256;
  const uint32_t pchunk=rows*token_bytes,nchunk=rows*norm_bytes;
  const uint32_t scratch_v=heads*pchunk,scratch_nk=2*heads*pchunk;
  const uint32_t scratch_nv=scratch_nk+heads*nchunk,scratch_size=scratch_nv+heads*nchunk;
  const uint32_t count=tq4?32:16;
  std::vector<uint8_t> expected(total,0xa5),state=expected,scratch(scratch_size,0xc3);
  std::vector<float> key(rows*heads*dim),value(key.size()),si(dim,1.f),so(dim,1.f),cb(16);
  for(uint32_t d=0;d<dim;++d) { si[d]=d%3?-1.f:1.f;so[d]=d%5?-1.f:1.f; }
  for(uint32_t i=0;i<16;++i) cb[i]=(static_cast<float>(i)-7.5f)/16.f;
  const float* transforms[]={si.data(),so.data(),cb.data(),si.data(),so.data(),cb.data()};
  int32_t position=0;
  QHPI_Tensor k=tensor(key.data(),1,rows,heads,dim),v=tensor(value.data(),1,rows,heads,dim);
  QHPI_Tensor a=tensor(si.data(),1,1,1,dim),b=tensor(so.data(),1,1,1,dim);
  QHPI_Tensor c=tensor(cb.data(),1,1,1,16),p=tensor(&position,1,1,1,1);
  const QHPI_Tensor* inputs_tq4[]={&k,&v,&a,&b,&c,&a,&b,&c,&p};
  const QHPI_Tensor* inputs_fp16[]={&k,&v,&p};
  const QHPI_Tensor*const* inputs=tq4?inputs_tq4:inputs_fp16;
  QHPI_Tensor output_tensors[32]; QHPI_Tensor*outputs[32];
  for(uint32_t i=0;i<count;++i) outputs[i]=&output_tensors[i];
  auto kernel=tq4?tqKvEncodeAppendAllHeadTq4Impl:tqKvEncodeAppendAllHeadFp16Impl;
  auto bind=[&](bool detached) {
    for(uint32_t h=0;h<heads;++h) {
      output_tensors[h]=tensor(detached?scratch.data()+h*pchunk:state.data()+pk+h*packed_stride+position*token_bytes,1,1,rows,width);
      output_tensors[8+h]=tensor(detached?scratch.data()+scratch_v+h*pchunk:state.data()+pv+h*packed_stride+position*token_bytes,1,1,rows,width);
      if(tq4) {
        output_tensors[16+h]=tensor(detached?scratch.data()+scratch_nk+h*nchunk:state.data()+nk+h*norm_stride+position*norm_bytes,1,1,rows,1);
        output_tensors[24+h]=tensor(detached?scratch.data()+scratch_nv+h*nchunk:state.data()+nv+h*norm_stride+position*norm_bytes,1,1,rows,1);
      }
    }
  };
  for(bool detached:{false,true}) for(uint32_t slices:{1u,2u,4u,8u}) {
    std::fill(expected.begin(),expected.end(),0xa5); state=expected;
    for(uint32_t chunk=0;chunk<2;++chunk) {
      position=static_cast<int32_t>(chunk*rows);bind(detached);
      std::fill(scratch.begin(),scratch.end(),0xc3); const auto before=state;
      for(size_t i=0;i<key.size();++i) {key[i]=std::sin(static_cast<float>(i+chunk)*0.17f);value[i]=std::cos(static_cast<float>(i+chunk)*0.11f);}
      key[0]=tq4?0.f:70000.f;value[0]=tq4?0.f:-70000.f;
      QHPI_RuntimeHandle runtime{slices,0};
      for(uint32_t slice=0;slice<slices;++slice) {
        runtime.slice=slice;
        if(tq4) {
          const TqTq4RawGeometry geometry{rows,heads,heads,dim,capacity,static_cast<uint32_t>(position),-1};
          assert(tqKvEncodeAppendAllHeadTq4Raw(&runtime,&geometry,transforms,key.data(),value.data(),expected.data()+pk,expected.data()+pv,reinterpret_cast<Float16*>(expected.data()+nk),reinterpret_cast<Float16*>(expected.data()+nv))==0);
        } else for(uint32_t h=slice;h<heads;h+=slices) for(uint32_t r=0;r<rows;++r) for(uint32_t d=0;d<dim;++d) {
          const size_t source=(static_cast<size_t>(r)*heads+h)*dim+d;
          const size_t destination=static_cast<size_t>(h)*packed_stride+(static_cast<uint32_t>(position)+r)*token_bytes+d*2;
          const Float16 kval=static_cast<Float16>(std::clamp(key[source],-65504.f,65504.f));
          const Float16 vval=static_cast<Float16>(std::clamp(value[source],-65504.f,65504.f));
          std::memcpy(expected.data()+pk+destination,&kval,2);std::memcpy(expected.data()+pv+destination,&vval,2);
        }
        assert(kernel(&runtime,count,outputs,tq4?9:3,inputs)==0);
      }
      if(detached) {
        assert(state==before);
        for(uint32_t h=0;h<heads;++h) {
          // Test-only QNN output delivery, never a host runtime KV copy.
          std::memcpy(state.data()+pk+h*packed_stride+position*token_bytes,output_tensors[h].data,pchunk);
          std::memcpy(state.data()+pv+h*packed_stride+position*token_bytes,output_tensors[8+h].data,pchunk);
          if(tq4) {
            std::memcpy(state.data()+nk+h*norm_stride+position*norm_bytes,output_tensors[16+h].data,nchunk);
            std::memcpy(state.data()+nv+h*norm_stride+position*norm_bytes,output_tensors[24+h].data,nchunk);
          }
        }
      }
      assert(state==expected);
    }
  }
  bind(true);const auto before=state,before_scratch=scratch;
  QHPI_RuntimeHandle runtime{1,0};
  auto reject=[&]() {assert(kernel(&runtime,count,outputs,tq4?9:3,inputs)!=0);assert(state==before && scratch==before_scratch);};
  output_tensors[count-1].shape.dims[2]++;reject();output_tensors[count-1].shape.dims[2]--;
  void* saved=output_tensors[count-1].data;output_tensors[count-1].data=nullptr;reject();output_tensors[count-1].data=saved;
  position=-1;reject();position=0;
  k.shape.dims[2]--;reject();k.shape.dims[2]++;
  assert(kernel(&runtime,tq4?4:2,outputs,tq4?9:3,inputs)!=0);
  assert(state==before && scratch==before_scratch);
  std::cout<<"APPEND_SLOTS_SCALAR_PASS encoding="<<argv[1]<<" rows="<<rows<<" chunks=2 slices=1,2,4,8 direct,detached\n";
}
'''


@pytest.fixture(scope="module")
def slot_kernel_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host compiler unavailable")
    root = tmp_path_factory.mktemp("append-slot-kernel")
    headers = root / "HTP/core"
    headers.mkdir(parents=True)
    (headers / "qhpi.h").write_text(QHPI_SHIM)
    (headers / "intrinsics.h").write_text("#pragma once\n")
    (root / "qhpi_example_utils.h").write_text('#include "HTP/core/qhpi.h"\n')
    (root / "harness.cpp").write_text(APPEND_HARNESS)
    output = root / "kernel"
    built = subprocess.run(
        [compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math",
         '-DTHIS_PKG_NAME_STR="test"', "-I", str(root), "-I", str(ROOT / "device"),
         str(ROOT / "device/tq_kv_encode_append_allhead_op.cpp"),
         str(root / "harness.cpp"), "-o", str(output)],
        text=True, capture_output=True, timeout=120,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    return output


@pytest.mark.parametrize("encoding", ["fp16", "tq4"])
@pytest.mark.parametrize("rows", [1, 16, 128])
def test_actual_kernels_preserve_committed_prefix_with_detached_outputs(
        slot_kernel_binary: Path, encoding: str, rows: int) -> None:
    completed = subprocess.run([str(slot_kernel_binary), encoding, str(rows)],
                               text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"APPEND_SLOTS_SCALAR_PASS encoding={encoding} rows={rows}" in completed.stdout
