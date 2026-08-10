from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "device" / "turboquant_custom_op_api.h"


_CONSUMER = r"""
#include <stddef.h>
#include "turboquant_custom_op_api.h"

#if TQ_CUSTOM_OP_API_VERSION != 1
#error "unexpected TurboQuant custom-op API version"
#endif
#if TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED != 1
#error "custom-op API must use CURRENT_PACKED semantics"
#endif

#ifdef __cplusplus
static_assert(sizeof(TqKvLayoutDescriptor) ==
              TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES);
static_assert(sizeof(TqAttentionExecutionDescriptor) ==
              TQ_ATTENTION_EXECUTION_DESCRIPTOR_V1_BYTES);
static_assert(offsetof(TqKvLayoutDescriptor, packed_k) == 64);
static_assert(offsetof(TqAttentionExecutionDescriptor,
                       dense_kv_materialization_bytes) == 48);
#else
_Static_assert(sizeof(TqKvLayoutDescriptor) ==
               TQ_KV_LAYOUT_DESCRIPTOR_V1_BYTES,
               "TqKvLayoutDescriptor v1 ABI drift");
_Static_assert(sizeof(TqAttentionExecutionDescriptor) ==
               TQ_ATTENTION_EXECUTION_DESCRIPTOR_V1_BYTES,
               "TqAttentionExecutionDescriptor v1 ABI drift");
_Static_assert(offsetof(TqKvLayoutDescriptor, packed_k) == 64,
               "TqKvLayoutDescriptor packed_k offset drift");
_Static_assert(offsetof(TqAttentionExecutionDescriptor,
                        dense_kv_materialization_bytes) == 48,
               "TqAttentionExecutionDescriptor dense byte offset drift");
#endif

static int consume_contract(void) {
  TqKvAppendKernel append = &tq_kv_append_cpu;
  TqDecodeAttentionKernel attention = &tq_decode_attention_cpu;
  TqDecodeAttentionKernel packed_online =
      &tq_decode_attention_packed_online_cpu;
  TqDecodeAttentionKernel htp_attention = &tq_decode_attention_htp;
#ifdef __cplusplus
  TqKvBufferDescriptor buffer = {};
  TqKvLayoutDescriptor layout = {};
  TqAttentionExecutionDescriptor execution = {};
  TqKvAppendInvocation append_call = {};
  TqDecodeAttentionInvocation attention_call = {};
#else
  TqKvBufferDescriptor buffer = {0};
  TqKvLayoutDescriptor layout = {0};
  TqAttentionExecutionDescriptor execution = {0};
  TqKvAppendInvocation append_call = {0};
  TqDecodeAttentionInvocation attention_call = {0};
#endif

  buffer.struct_version = TQ_CUSTOM_OP_API_VERSION;
  buffer.semantics = TQ_CUSTOM_OP_SEMANTICS_CURRENT_PACKED;
  append_call.kv_buffer = &buffer;
  attention_call.kv_buffer = &buffer;
  layout.struct_version = TQ_KV_LAYOUT_DESCRIPTOR_VERSION;
  layout.struct_bytes = sizeof(layout);
  execution.struct_version = TQ_ATTENTION_EXECUTION_DESCRIPTOR_VERSION;
  execution.struct_bytes = sizeof(execution);
  return append != 0 && attention != 0 && packed_online != 0 &&
         htp_attention != 0 &&
         layout.struct_version == 1 && execution.struct_version == 1 &&
         append_call.kv_buffer == attention_call.kv_buffer;
}

int tq_header_consumer(void) {
  return consume_contract();
}
"""

_PRIOR_COUNT_CONSUMER = r"""
#include <stdint.h>
#include <string.h>

#include "turboquant_custom_op_api.h"

int main(void) {
  uint64_t count = 0;
  if (strcmp(TQ_CUSTOM_OP_ABI_ID, "tq_custom_op_current_packed_v1") != 0) {
    return 1;
  }
  if (tq_expected_prior_vector_reads(4, 2, 16, &count) != TQ_STATUS_OK ||
      count != UINT64_C(128)) {
    return 2;
  }
  if (tq_expected_prior_vector_reads(
          UINT32_MAX, UINT32_MAX, UINT32_MAX, &count) !=
      TQ_STATUS_INVALID_ARGUMENT) {
    return 3;
  }
  if (tq_expected_prior_vector_reads(1, 1, 1, 0) !=
      TQ_STATUS_INVALID_ARGUMENT) {
    return 4;
  }
  return 0;
}
"""


@pytest.mark.parametrize(
    ("compiler_name", "standard", "suffix"),
    (("cc", "c11", ".c"), ("c++", "c++17", ".cpp")),
)
def test_public_custom_op_header_is_portable_and_dispatch_compatible(
    tmp_path: Path, compiler_name: str, standard: str, suffix: str
):
    compiler = shutil.which(compiler_name)
    if compiler is None:
        pytest.skip(f"{compiler_name} is unavailable")
    source = tmp_path / f"consumer{suffix}"
    output = tmp_path / "consumer.o"
    source.write_text(_CONSUMER)

    subprocess.run(
        [
            compiler,
            f"-std={standard}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-I",
            str(HEADER.parent),
            "-c",
            str(source),
            "-o",
            str(output),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert output.is_file()


@pytest.mark.parametrize(
    ("compiler_name", "standard", "suffix"),
    (("cc", "c11", ".c"), ("c++", "c++17", ".cpp")),
)
def test_prior_read_count_includes_every_query_row(
    tmp_path: Path, compiler_name: str, standard: str, suffix: str
):
    compiler = shutil.which(compiler_name)
    if compiler is None:
        pytest.skip(f"{compiler_name} is unavailable")
    source = tmp_path / f"prior_count{suffix}"
    output = tmp_path / "prior_count"
    source.write_text(_PRIOR_COUNT_CONSUMER)

    subprocess.run(
        [
            compiler,
            f"-std={standard}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-I",
            str(HEADER.parent),
            str(source),
            "-o",
            str(output),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    subprocess.run([str(output)], check=True, text=True, capture_output=True)
