from __future__ import annotations

import subprocess
import shutil
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_phase4_foundation_script_is_fail_closed_and_reproducible():
    script = ROOT / "scripts" / "validation" / "attention_foundation.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    source = script.read_text()
    assert "set -euo pipefail" in source
    assert "all_heads_one_execute=1" in source
    assert "persistent_plane_registrations=" in source
    assert "plane_reregistrations=0" in source
    assert "current_packed_descriptor=1" in source
    assert "production_cache_factory=1" in source
    assert "dense_kv_materialization_bytes=0" in source
    assert '[[ "$failures" != 0 ]]' in source


def test_fused_attention_op_is_all_head_direct_packed_online_softmax():
    source = (ROOT / "device" / "tq_decode_attention_fused_op.cpp").read_text()
    assert "TQ_ATTN_TOKEN_TILE 16" in source
    assert "tq_online_weights" in source
    assert "tq_pv_update" in source
    assert "TqDecodeAttentionFp16" in source
    assert "TqDecodeAttentionTq4" in source
    assert "for (uint32_t kv_head = slice;" in source
    assert "for (uint32_t row_base = 0;" in source
    assert "for (uint32_t tile = 0; tile < block_allowed" in source
    assert "qhpi_num_slices(runtime)" in source
    assert ".multithreaded = TQ_ATTN_PROFILE ? false : true" in source
    assert "sequence_length == *query_position + *rows" in source
    assert "[TQ_ATTN_MAX_DIM]" in source
    assert "max_tokens * query_heads * head_dim" not in source


def test_phase4_graph_exposes_one_layer_slices_and_scalar_positions():
    source = (ROOT / "device" / "tq_htp_decode_attention_model.cpp").read_text()
    assert '"packed_k"' in source
    assert '"packed_v"' in source
    assert '"k_metadata"' in source
    assert '"v_metadata"' in source
    assert '"layer"' in source
    assert '"query_position"' in source
    assert '"sequence_length"' in source
    assert "static uint32_t packed_dims[] = {1, TQ_ATTN_KV_HEADS" in source
    assert "static uint32_t norm_dims[] = {1, TQ_ATTN_KV_HEADS" in source
    assert "TQ_ATTN_LAYERS, TQ_ATTN_KV_HEADS" not in source
    assert "TQ_ATTN_MAX_TOKENS" in source
    assert "model.addNode" in source


def test_probe_registers_all_current_packed_layer_slices_once_and_reuses_handles():
    source = (ROOT / "device" / "tq_htp_decode_attention_probe.cpp").read_text()
    registration_end = source.index("std::vector<Qnn_Tensor_t> input_tensors")
    execute_loop = source.index("for (uint32_t trial = 0; trial < 2; ++trial)")
    assert registration_end < execute_loop
    loop_body = source[execute_loop:]
    assert "register_region(" not in loop_body.split(
        "ATTENTION_FOUNDATION_SUMMARY", 1
    )[0]
    assert "graph_executes=1" in source
    assert "uint32_t plane_reregistrations = 0" in source
    assert "tq_test_make_fp16_rpcmem_cache" in source
    assert "tq_test_make_tq4_rpcmem_cache" in source
    assert "tq_kv_layout_describe(&buffer, &layout" in source
    assert "layout.packed_k.offset" in source
    assert "packed_k_layer_handles" in source
    assert "scalars[0] = 0" in source
    assert "tq_kv_append_cpu(&append)" in source
    assert "tq_decode_attention_cpu(&reference_call)" in source
    assert "layer_transform_updates" in source


def test_public_layout_extension_is_additive_and_future_ready():
    header = (ROOT / "device" / "turboquant_custom_op_api.h").read_text()
    assert '#define TQ_CUSTOM_OP_API_VERSION UINT32_C(1)' in header
    assert '#define TQ_CUSTOM_OP_ABI_ID "tq_custom_op_current_packed_v1"' in header
    assert "typedef struct TqKvLayoutDescriptor" in header
    assert "uint32_t struct_bytes;" in header
    assert "TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES UINT32_C(288)" in header
    assert "TQ_ATTENTION_EXECUTION_DESCRIPTOR_V1_BYTES UINT32_C(120)" in header
    assert "uint32_t hot_window_tokens;" in header
    assert "uint32_t hot_encoding;" in header
    assert "uint32_t cold_encoding;" in header
    assert "uint32_t token_block_size;" in header
    assert "TQ_KV_LAYOUT_FLAG_MIXED_PRECISION" in header
    assert "TQ_ATTENTION_DISPATCH_ONE_LAYER_ALL_HEADS" in header
    assert "TQ_ATTENTION_KV_ACCESS_DIRECT_PACKED_TILES" in header
    assert "TQ_ATTENTION_SOFTMAX_ONLINE" in header


def test_packed_online_cpu_oracle_matches_two_pass_reference(tmp_path: Path):
    compiler = shutil.which("c++")
    qnn_include = Path("/home/hjw/qairt/2.48.0.260626/include/QNN")
    if compiler is None or not qnn_include.is_dir():
        pytest.skip("host C++ compiler or QAIRT headers are unavailable")
    output = tmp_path / "phase4_cpu_probe"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-DTQ_KV_APPEND_NO_MAIN",
            "-DTQ_KV_APPEND_TEST_SUPPORT",
            "-I",
            str(qnn_include),
            "-I",
            str(ROOT / "device"),
            str(ROOT / "device" / "runtime" / "turboquant_full_model.cpp"),
            str(ROOT / "tests" / "cpp" / "phase4_attention_contract_probe.cpp"),
            "-ldl",
            "-o",
            str(output),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    completed = subprocess.run(
        [str(output), str(tmp_path)], check=True, text=True, capture_output=True
    )
    assert "CPU_FOUNDATION encoding=fp16" in completed.stdout
    assert "CPU_FOUNDATION encoding=tq4" in completed.stdout
    assert completed.stdout.count("pass=1") == 2
