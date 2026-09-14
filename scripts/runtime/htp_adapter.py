#!/usr/bin/env python3
"""Build and audit production fused-attention and resident-decoder artifacts.

The builder is intentionally independent of the multi-GiB linear contexts.  It
reads ``full_model.plan`` and emits a model-specific unified op package plus
M=1/M=16/M=128 attention model libraries. Existing offline linear contexts are
reused unchanged.

Two validation axes are kept separate:

* CPU attention vs HTP attention with the same KV policy: implementation
  correctness.
* HTP FP16 KV vs HTP TQ4 KV: quantization-quality loss.

The normal build has no DSP timer reads.  ``--profile`` builds a separate
instrumented package/model pair whose second output reports qtimer ticks for
K load/decode, QK, online softmax, V load/decode, PV and normalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from turboquant_qnn.runtime.full_model import canonical_json
from turboquant_qnn.runtime.performance import parse_performance_log


ROOT = Path(__file__).resolve().parents[2]
ATTENTION_OP = ROOT / "device/tq_decode_attention_fused_op.cpp"
APPEND_FP16_OP = ROOT / "device/tq_kv_append_fp16_op.cpp"
APPEND_TQ4_OP = ROOT / "device/tq_kv_append_tq4_op.cpp"
HEAD_APPEND_FP16_MODEL = ROOT / "device/tq_htp_kv_append_model.cpp"
HEAD_APPEND_TQ4_MODEL = ROOT / "device/tq_htp_kv_append_tq4_model.cpp"
ATTENTION_MODEL = ROOT / "device/tq_htp_decode_attention_model.cpp"
ALLHEAD_APPEND_OP = ROOT / "device/tq_kv_encode_append_allhead_op.cpp"
LAYER_APPEND_MODEL = ROOT / "device/tq_htp_kv_encode_append_allhead_model.cpp"
FUSED_EA_ATTENTION_OP = ROOT / "device/tq_encode_append_attention_fused_op.cpp"
STATE_EA_ATTENTION_OP = ROOT / "device/tq_encode_append_attention_state_op.cpp"
TQ4_RAW_KERNEL_HEADER = ROOT / "device/tq_tq4_raw_kernels.h"
FUSED_EA_ATTENTION_MODEL = ROOT / "device/tq_htp_encode_append_attention_model.cpp"
DECODER_OP = ROOT / "device/tq_decoder_resident_op.cpp"
DECODER_MODEL = ROOT / "device/tq_htp_decoder_resident_model.cpp"
DECODER_ADAPTER = ROOT / "device/tq_decoder_resident_htp.cpp"
DECODER_API = ROOT / "device/tq_decoder_resident_api.h"
ATTENTION_SHADOW_MAX_RELATIVE_RMS = 2.0e-4
ATTENTION_SHADOW_MIN_COSINE = 0.999999
ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS = 5.0e-5
STRICT_QFLOAT_FLAGS = (
    "-mhvx-qfloat -mhvx-ieee-fp -mllvm -enable-xqf-gen=true "
    "-mllvm -hexagon-qfloat-mode=strict-ieee"
)


def positive_sorted_csv(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers"
        ) from error
    if (
        not values
        or any(value <= 0 for value in values)
        or tuple(sorted(set(values))) != values
    ):
        raise argparse.ArgumentTypeError(
            "values must be positive, sorted and unique"
        )
    return values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_plan(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            result[key] = value
    required = {
        "model.num_layers",
        "model.hidden_size",
        "model.intermediate_size",
        "model.num_query_heads",
        "model.num_kv_heads",
        "model.head_dim",
        "model.vocab_size",
        "model.prefill_tokens",
        "model.decode_steps",
        "cache.max_tokens",
    }
    missing = sorted(required - result.keys())
    if missing:
        raise ValueError(f"full_model.plan is missing Phase-4 geometry: {missing}")
    return result


def run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def patch_interface(path: Path, *, profiled: bool) -> None:
    text = path.read_text()
    text = text.replace(
        'static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";',
        'static constexpr auto sg_opNameSoftmaxCrouton = "Softmax_Crouton";\n'
        'static constexpr auto sg_opNameTqKvAppendFp16 = "TqKvAppendFp16";\n'
        'static constexpr auto sg_opNameTqKvAppendTq4 = "TqKvAppendTq4";\n'
        'static constexpr auto sg_opNameTqKvEncodeAppendAllHeadFp16 = "TqKvEncodeAppendAllHeadFp16";\n'
        'static constexpr auto sg_opNameTqKvEncodeAppendAllHeadTq4 = "TqKvEncodeAppendAllHeadTq4";\n'
        'static constexpr auto sg_opNameTqAttentionFp16 = "TqDecodeAttentionFp16";\n'
        'static constexpr auto sg_opNameTqAttentionTq4 = "TqDecodeAttentionTq4";\n'
        'static constexpr auto sg_opNameTqEncodeAppendAttentionTq4 = "TqEncodeAppendAttentionTq4";\n'
        'static constexpr auto sg_opNameTqEncodeAppendAttentionTq4Chunk = "TqEncodeAppendAttentionTq4Chunk";\n'
        'static constexpr auto sg_opNameTqDecodeAttentionTq4Chunk = "TqDecodeAttentionTq4Chunk";\n'
        'static constexpr auto sg_opNameTqDecoderRmsNorm = "TqDecoderRmsNorm";\n'
        'static constexpr auto sg_opNameTqDecoderHeadNormRope = "TqDecoderHeadNormRope";\n'
        'static constexpr auto sg_opNameTqDecoderCastF16F32 = "TqDecoderCastF16F32";\n'
        'static constexpr auto sg_opNameTqDecoderCastF32F16 = "TqDecoderCastF32F16";\n'
        'static constexpr auto sg_opNameTqDecoderResidualRmsNorm = "TqDecoderResidualRmsNorm";\n'
        'static constexpr auto sg_opNameTqDecoderSiluMultiply = "TqDecoderSiluMultiply";\n'
        'static constexpr auto sg_opNameTqDecoderResidual = "TqDecoderResidual";',
    )
    text = text.replace(
        'static std::array<const char *, 4> sg_opNames{\n'
        '    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n'
        '     sg_opNameSoftmaxCrouton}};',
        'static std::array<const char *, 20> sg_opNames{\n'
        '    {sg_opNameRelu, sg_opNameMaxPool2d, sg_opNameSoftmax,\n'
        '     sg_opNameSoftmaxCrouton, sg_opNameTqKvAppendFp16,\n'
        '     sg_opNameTqKvAppendTq4, sg_opNameTqAttentionFp16,\n'
        '     sg_opNameTqKvEncodeAppendAllHeadFp16,\n'
        '     sg_opNameTqKvEncodeAppendAllHeadTq4,\n'
        '     sg_opNameTqAttentionTq4, sg_opNameTqEncodeAppendAttentionTq4,\n'
        '     sg_opNameTqEncodeAppendAttentionTq4Chunk,\n'
        '     sg_opNameTqDecodeAttentionTq4Chunk,\n'
        '     sg_opNameTqDecoderRmsNorm,\n'
        '     sg_opNameTqDecoderHeadNormRope, sg_opNameTqDecoderCastF16F32,\n'
        '     sg_opNameTqDecoderCastF32F16, sg_opNameTqDecoderResidualRmsNorm,\n'
        '     sg_opNameTqDecoderSiluMultiply, sg_opNameTqDecoderResidual}};',
    )
    needle = """  } else {
    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }

  return QNN_SUCCESS;
}"""
    outputs = 2 if profiled else 1
    replacement = f"""  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvAppendFp16) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 1 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvAppendTq4) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 4 ||
        opConfig.v1.numOfOutputs != 2)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvEncodeAppendAllHeadFp16) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 3 ||
        opConfig.v1.numOfOutputs != 16)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqKvEncodeAppendAllHeadTq4) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 9 ||
        opConfig.v1.numOfOutputs != 32)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqAttentionFp16) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 7 ||
        opConfig.v1.numOfOutputs != {outputs})
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqAttentionTq4) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 15 ||
        opConfig.v1.numOfOutputs != {outputs})
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqEncodeAppendAttentionTq4) {{
    // Retired whole-plane output ABI cannot preserve previously committed KV
    // when QNN materializes outputs. Old model libraries must fail closed.
    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqEncodeAppendAttentionTq4Chunk) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 16 ||
        opConfig.v1.numOfOutputs != 33)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqDecodeAttentionTq4Chunk) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 46 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqDecoderRmsNorm) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 3 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqDecoderHeadNormRope) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 5 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqDecoderCastF16F32 ||
                         std::string(opConfig.v1.typeName) == sg_opNameTqDecoderCastF32F16) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 1 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqDecoderResidualRmsNorm) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 4 ||
        opConfig.v1.numOfOutputs != 2)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else if (std::string(opConfig.v1.typeName) == sg_opNameTqDecoderSiluMultiply ||
                         std::string(opConfig.v1.typeName) == sg_opNameTqDecoderResidual) {{
    if (opConfig.v1.numOfParams != 0 || opConfig.v1.numOfInputs != 2 ||
        opConfig.v1.numOfOutputs != 1)
      return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }} else {{
    return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
  }}

  return QNN_SUCCESS;
}}"""
    if needle not in text:
        raise RuntimeError("QAIRT op-package validation patch anchor changed")
    text = text.replace(needle, replacement)
    text = text.replace(
        "extern void register_softmax_ops();",
        "extern void register_softmax_ops();\n"
        "extern void register_tq_kv_append_fp16_ops();\n"
        "extern void register_tq_kv_append_tq4_ops();\n"
        "extern void register_tq_kv_encode_append_allhead_ops();\n"
        "extern void register_tq_decode_attention_ops();\n"
        "extern void register_tq_encode_append_attention_ops();\n"
        "extern void register_tq_encode_append_attention_state_ops();\n"
        "extern void register_tq_decoder_resident_ops();",
    )
    text = text.replace(
        "  register_softmax_ops();\n  return THIS_PKG_NAME_STR;",
        "  register_softmax_ops();\n"
        "  register_tq_kv_append_fp16_ops();\n"
        "  register_tq_kv_append_tq4_ops();\n"
        "  register_tq_kv_encode_append_allhead_ops();\n"
        "  register_tq_decode_attention_ops();\n"
        "  register_tq_encode_append_attention_ops();\n"
        "  register_tq_encode_append_attention_state_ops();\n"
        "  register_tq_decoder_resident_ops();\n"
        "  return THIS_PKG_NAME_STR;",
    )
    for marker in (
        "TqKvAppendFp16",
        "TqKvAppendTq4",
        "TqKvEncodeAppendAllHeadFp16",
        "TqKvEncodeAppendAllHeadTq4",
        "TqDecodeAttentionFp16",
        "TqDecodeAttentionTq4",
        "TqEncodeAppendAttentionTq4",
        "TqEncodeAppendAttentionTq4Chunk",
        "register_tq_encode_append_attention_state_ops",
        "register_tq_decode_attention_ops",
        "TqDecoderRmsNorm",
        "TqDecoderHeadNormRope",
        "TqDecoderResidualRmsNorm",
        "register_tq_decoder_resident_ops",
    ):
        if marker not in text:
            raise RuntimeError(f"QAIRT interface patch omitted {marker}")
    path.write_text(text)


def patch_v81_strict_qfloat_flags(path: Path) -> None:
    text = path.read_text()
    text = text.replace(
        "OP_SOURCES = $(wildcard *.cpp)",
        "OP_SOURCES = $(filter-out tq_decode_attention_scalar_oracle.cpp,$(wildcard *.cpp))",
    )
    needle = "$(WORK)/hexagon-v81/%.o: %.cpp | $(WORK)/hexagon-v81"
    if text.count(needle) != 1:
        raise RuntimeError("QAIRT V81 qfloat build-flags anchor changed")
    text += (
        "\n# TurboQuant fused attention only: preserve stock-op numerical flags.\n"
        "$(WORK)/hexagon-v81/tq_decode_attention_fused_op.o: "
        f"HEXAGON_CXX_FLAGS_V81 += {STRICT_QFLOAT_FLAGS}\n"
    )
    path.write_text(text)


def decoder_attention_memory(args: argparse.Namespace) -> str:
    """One explicit source-level option shared by all package targets."""
    memory = getattr(args, "decoder_attention_memory", "ddr")
    if memory not in ("ddr", "auto"):
        raise ValueError("decoder attention memory must be ddr or auto")
    return memory


def build_package(args: argparse.Namespace, output: Path) -> None:
    memory = decoder_attention_memory(args)
    prefill = getattr(args, "prefill_kernel_mode", "scalar")
    if prefill not in ("scalar", "reuse"):
        raise ValueError("prefill kernel mode must be scalar or reuse")
    reconstruction = getattr(args, "attention_reconstruction_mode", "scalar")
    if reconstruction not in ("scalar", "hvx"):
        raise ValueError("attention reconstruction mode must be scalar or hvx")
    row_block = getattr(args, "attention_row_block", 4)
    if row_block not in (1, 4, 8, 16):
        raise ValueError("attention row block must be 1, 4, 8 or 16")
    prefill_fast = bool(getattr(args, "prefill_fast", False))
    if prefill_fast and prefill != "reuse":
        raise ValueError("--prefill-fast requires --prefill-kernel-mode reuse")
    kernel_diagnostic = bool(getattr(args, "kernel_diagnostic", False))
    if kernel_diagnostic and args.profile:
        raise ValueError("kernel diagnostic preserves graph signatures; do not combine with legacy --profile")
    qnn = Path(args.sdk_root)
    hexagon = Path(args.hexagon_root)
    build = output / "oppkg_build"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    stock = qnn / "examples/QNN/OpPackage/HTP/QHPI"
    for source in (*stock.glob("*.cpp"), *stock.glob("*.h")):
        shutil.copy2(source, build / source.name)
    shutil.copy2(qnn / "examples/QNN/OpPackage/HTP/Makefile", build / "Makefile")
    patch_v81_strict_qfloat_flags(build / "Makefile")
    shutil.copy2(APPEND_FP16_OP, build / APPEND_FP16_OP.name)
    shutil.copy2(APPEND_TQ4_OP, build / APPEND_TQ4_OP.name)
    (build / ALLHEAD_APPEND_OP.name).write_text(
        "#define TQ_USE_TENSOR_PROPERTIES 1\n" + ALLHEAD_APPEND_OP.read_text()
    )
    shutil.copy2(FUSED_EA_ATTENTION_OP, build / FUSED_EA_ATTENTION_OP.name)
    # Keep the injected option in the hashed build source, not only in a
    # transient compiler command. x86, ARM and V81 must share this signature.
    (build / STATE_EA_ATTENTION_OP.name).write_text(
        f"#define TQ_EA_DDR_ONLY {int(memory == 'ddr')}\n"
        f"#define TQ_KERNEL_DIAGNOSTIC {int(kernel_diagnostic)}\n"
        + STATE_EA_ATTENTION_OP.read_text()
    )
    shutil.copy2(TQ4_RAW_KERNEL_HEADER, build / TQ4_RAW_KERNEL_HEADER.name)
    diagnostic_header = ATTENTION_OP.parent / "tq_kernel_diagnostic.h"
    shutil.copy2(diagnostic_header, build / diagnostic_header.name)
    (build / DECODER_OP.name).write_text(
        f"#define TQ_PREFILL_REUSE {int(prefill == 'reuse')}\n"
        f"#define TQ_PREFILL_FAST {int(prefill_fast)}\n" + DECODER_OP.read_text()
    )
    attention_text = (f"#define TQ_ATTN_HVX_RECON {int(reconstruction == 'hvx')}\n"
                      f"#define TQ_ATTN_ROW_BLOCK {row_block}\n"
                      f"#define TQ_KERNEL_DIAGNOSTIC {int(kernel_diagnostic)}\n"
                      + ATTENTION_OP.read_text())
    if args.profile:
        attention_text = "#define TQ_ATTN_PROFILE 1\n" + attention_text
    (build / ATTENTION_OP.name).write_text(attention_text)
    patch_interface(build / "ExampleOpPackageInterface.cpp", profiled=args.profile)

    env = os.environ.copy()
    env["QNN_SDK_ROOT"] = str(qnn)
    overrides = [
        f"QNN_INCLUDE={qnn / 'include/QNN'}",
        f"HEXAGON_SDK_ROOT={hexagon}",
    ]
    for arch in ("V81", "V79", "V75", "V73", "V69", "V68", "V85", "X86"):
        overrides.append(f"HEXAGON_SDK_ROOT_{arch}={hexagon}")
    overrides.extend(
        (
            f"HEXAGON_TOOLS_VERSION_V81={args.hexagon_tools_version}",
            f"HEXAGON_TOOLS_VERSION_X86={args.hexagon_tools_version}",
        )
    )
    run(["make", "htp_v81", *overrides], cwd=build, env=env)
    run(
        [
            "make",
            "htp_aarch64",
            *overrides,
            f"ANDROID_NDK_ROOT={args.ndk_root}",
        ],
        cwd=build,
        env=env,
    )
    if getattr(args, "build_x86", False):
        # Build before adding the standalone scalar oracle source below; it
        # deliberately must not be linked into the production package.
        run(["make", "htp_x86", *overrides], cwd=build, env=env)
        shutil.copy2(
            build / "build/x86_64-linux-clang/libQnnHtpOpPackageExample.so",
            output / "libOpPkgExample_x86.so",
        )
    # Keep a V81 scalar-oracle object beside the production artifacts.  It is
    # deliberately compiled, but never linked into the package, and provides a
    # toolchain-level check that the compile-time fallback remains buildable.
    oracle_source = build / "tq_decode_attention_scalar_oracle.cpp"
    oracle_source.write_text(
        "#define TQ_ATTN_HVX_MATH 0\n#define TQ_ATTN_HVX_RECON 0\n" + ATTENTION_OP.read_text()
    )
    oracle_object = "build/hexagon-v81/tq_decode_attention_scalar_oracle.o"
    run(["make", oracle_object, *overrides], cwd=build, env=env)
    shutil.copy2(build / oracle_object, output / "tq_decode_attention_scalar_oracle_v81.o")
    shutil.copy2(
        build / "build/hexagon-v81/libQnnHtpOpPackageExample.so",
        output / "libOpPkgExample_v81skel.so",
    )
    shutil.copy2(
        build / "build/aarch64-android/libQnnHtpOpPackageExample.so",
        output / "libOpPkgExample_arm.so",
    )
    package_names = ["libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so"]
    if getattr(args, "build_x86", False):
        package_names.append("libOpPkgExample_x86.so")
    package_receipt = {
        "schema_version": 1,
        "profile_instrumented": bool(args.profile),
        "kernel_diagnostic": kernel_diagnostic,
        "kernel_diagnostic_transport": "farf-v2" if kernel_diagnostic else "none",
        "decoder_attention_memory": memory,
        "prefill_kernel_mode": prefill,
        "attention_reconstruction_mode": reconstruction,
        "attention_row_block": row_block,
        "prefill_fast": prefill_fast,
        "compile_definitions": {
            "TQ_PREFILL_REUSE": int(prefill == "reuse"),
            "TQ_PREFILL_FAST": int(prefill_fast),
            "TQ_ATTN_HVX_RECON": int(reconstruction == "hvx"),
            "TQ_ATTN_ROW_BLOCK": row_block,
            "TQ_KERNEL_DIAGNOSTIC": int(kernel_diagnostic),
            "TQ_EA_DDR_ONLY": int(memory == "ddr"),
            "TQ_USE_TENSOR_PROPERTIES": 1,
        },
        "artifact_sha256": {name: sha256(output / name) for name in package_names},
        "source_sha256": {
            path.name: sha256(path)
            for path in sorted((*build.glob("*.cpp"), *build.glob("*.h")))
            if path.name != "tq_decode_attention_scalar_oracle.cpp"
        },
    }
    (output / "op_package_build_receipt.json").write_text(
        json.dumps(package_receipt, indent=2, sort_keys=True) + "\n")


def capacity_for(
    plan: dict[str, str], encoding: str, capacity_mode: str = "active"
) -> int:
    if encoding == "tq4" and capacity_mode == "plan":
        return int(plan["cache.max_tokens"])
    if plan.get("execution.profile") == "chunk_ppl_128":
        active = int(plan["input_ids.count"])
    else:
        active = int(plan["model.prefill_tokens"]) + int(plan["model.decode_steps"])
    # A CURRENT_PACKED TQ4 norm is FP16 and each head begins at a 64-byte
    # boundary.  Multiples of 32 tokens make the complete norm plane dense,
    # which is required for one persistent QNN tensor memhandle.
    return ((active + 31) // 32) * 32 if encoding == "tq4" else active


def build_models(args: argparse.Namespace, output: Path, plan: dict[str, str]) -> None:
    qnn = Path(args.sdk_root)
    env = os.environ.copy()
    env["QNN_SDK_ROOT"] = str(qnn)
    env["PATH"] = f"{qnn / 'bin/x86_64-linux-clang'}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = (
        f"{qnn / 'lib/x86_64-linux-clang'}:{env.get('LD_LIBRARY_PATH', '')}"
    )
    env["PYTHONPATH"] = f"{qnn / 'lib/python'}:{env.get('PYTHONPATH', '')}"
    geometry = {
        "TQ_ATTN_LAYERS": int(plan["model.num_layers"]),
        "TQ_ATTN_QUERY_HEADS": int(plan["model.num_query_heads"]),
        "TQ_ATTN_KV_HEADS": int(plan["model.num_kv_heads"]),
        "TQ_ATTN_HEAD_DIM": int(plan["model.head_dim"]),
    }
    generator = qnn / "bin/x86_64-linux-clang/qnn-model-lib-generator"
    for encoding in ("fp16", "tq4"):
        rows_and_labels = ((1, "decode"), (16, "prefill_r16"), (128, "prefill_r128"))
        for rows, label in rows_and_labels:
            defines = {
                **geometry,
                "TQ_ATTN_TQ4": int(encoding == "tq4"),
                "TQ_ATTN_ROWS": rows,
                "TQ_ATTN_MAX_TOKENS": capacity_for(
                    plan, encoding, args.kv_capacity
                ),
                "TQ_ATTN_PROFILE": int(args.profile),
            }
            source = output / f"attention_{encoding}_{label}.cpp"
            source.write_text(
                "".join(f"#define {key} {value}\n" for key, value in defines.items())
                + ATTENTION_MODEL.read_text()
            )
            library = f"qnn_tqattn_{encoding}_{label}"
            model_output = output / f"model_{encoding}_{label}"
            run(
                [
                    str(generator),
                    "-c",
                    source.name,
                    "-t",
                    "aarch64-android",
                    "-l",
                    library,
                    "-o",
                    model_output.name,
                ],
                cwd=output,
                env=env,
            )
            shutil.copy2(
                model_output / "aarch64-android" / f"lib{library}.so",
                output / f"lib{library}.so",
            )

            layer_defines = {
                "TQ_EA_TQ4": int(encoding == "tq4"),
                "TQ_EA_ROWS": rows,
                "TQ_EA_KV_HEADS": int(plan["model.num_kv_heads"]),
                "TQ_EA_HEAD_DIM": int(plan["model.head_dim"]),
                "TQ_EA_MAX_TOKENS": capacity_for(
                    plan, encoding, args.kv_capacity
                ),
            }
            layer_source = output / f"encode_append_layer_{encoding}_{label}.cpp"
            layer_source.write_text(
                "".join(
                    f"#define {key} {value}\n"
                    for key, value in layer_defines.items()
                )
                + LAYER_APPEND_MODEL.read_text()
            )
            layer_library = f"qnn_tqea_layer_{encoding}_{label}"
            layer_output = output / f"model_encode_append_layer_{encoding}_{label}"
            run(
                [
                    str(generator),
                    "-c",
                    layer_source.name,
                    "-t",
                    "aarch64-android",
                    "-l",
                    layer_library,
                    "-o",
                    layer_output.name,
                ],
                cwd=output,
                env=env,
            )
            shutil.copy2(
                layer_output / "aarch64-android" / f"lib{layer_library}.so",
                output / f"lib{layer_library}.so",
            )

            if encoding == "tq4":
                fused_defines = {
                    "TQ_FUSED_ROWS": rows,
                    "TQ_FUSED_QUERY_HEADS": int(plan["model.num_query_heads"]),
                    "TQ_FUSED_KV_HEADS": int(plan["model.num_kv_heads"]),
                    "TQ_FUSED_HEAD_DIM": int(plan["model.head_dim"]),
                    "TQ_FUSED_MAX_TOKENS": capacity_for(
                        plan, encoding, args.kv_capacity
                    ),
                }
                fused_source = output / f"encode_append_attention_tq4_{label}.cpp"
                fused_source.write_text(
                    "".join(
                        f"#define {key} {value}\n"
                        for key, value in fused_defines.items()
                    )
                    + FUSED_EA_ATTENTION_MODEL.read_text()
                )
                fused_library = f"qnn_tqea_attention_tq4_{label}"
                fused_output = output / f"model_encode_append_attention_tq4_{label}"
                run(
                    [
                        str(generator),
                        "-c",
                        fused_source.name,
                        "-t",
                        "aarch64-android",
                        "-l",
                        fused_library,
                        "-o",
                        fused_output.name,
                    ],
                    cwd=output,
                    env=env,
                )
                shutil.copy2(
                    fused_output / "aarch64-android" / f"lib{fused_library}.so",
                    output / f"lib{fused_library}.so",
                )

            # Preserve the Head execution plans in the same self-contained
            # adapter bundle. Layer plans use the all-head model above.
            head_source = output / f"encode_append_head_{encoding}_{label}.cpp"
            head_source.write_text(
                f"#define TQ_MODEL_ROWS {rows}\n"
                + (
                    HEAD_APPEND_TQ4_MODEL.read_text()
                    if encoding == "tq4"
                    else HEAD_APPEND_FP16_MODEL.read_text()
                )
            )
            head_library = (
                f"qnn_tq4_{label}"
                if encoding == "tq4"
                else f"qnn_tqkv_{label}"
            )
            head_output = output / f"model_encode_append_head_{encoding}_{label}"
            run(
                [
                    str(generator),
                    "-c",
                    head_source.name,
                    "-t",
                    "aarch64-android",
                    "-l",
                    head_library,
                    "-o",
                    head_output.name,
                ],
                cwd=output,
                env=env,
            )
            shutil.copy2(
                head_output / "aarch64-android" / f"lib{head_library}.so",
                output / f"lib{head_library}.so",
            )

    decoder_geometry = {
        "TQ_DECODER_HIDDEN": int(plan["model.hidden_size"]),
        "TQ_DECODER_INTERMEDIATE": int(plan["model.intermediate_size"]),
        "TQ_DECODER_QUERY_HEADS": int(plan["model.num_query_heads"]),
        "TQ_DECODER_KV_HEADS": int(plan["model.num_kv_heads"]),
        "TQ_DECODER_HEAD_DIM": int(plan["model.head_dim"]),
    }
    for rows, label in ((1, "decode"), (16, "prefill_r16"), (128, "prefill_r128")):
        source = output / f"decoder_{label}.cpp"
        source.write_text(
            f"#define TQ_DECODER_ROWS {rows}\n"
            + "".join(
                f"#define {key} {value}\n"
                for key, value in decoder_geometry.items()
            )
            + DECODER_MODEL.read_text()
        )
        library = f"qnn_tqdecoder_{label}"
        model_output = output / f"model_decoder_{label}"
        run(
            [
                str(generator),
                "-c",
                source.name,
                "-t",
                "aarch64-android",
                "-l",
                library,
                "-o",
                model_output.name,
            ],
            cwd=output,
            env=env,
        )
        shutil.copy2(
            model_output / "aarch64-android" / f"lib{library}.so",
            output / f"lib{library}.so",
        )


def runtime_shared_libraries(output: Path) -> list[Path]:
    """The optional x86 package is an offline tool, never an Android artifact."""
    return sorted(path for path in output.glob("*.so")
                  if path.is_file() and path.name != "libOpPkgExample_x86.so")


def build_adapter(args: argparse.Namespace) -> None:
    memory = decoder_attention_memory(args)
    plan_path = args.plan.resolve()
    output = args.output_dir.resolve()
    if output.exists() and args.force:
        shutil.rmtree(output)
    if output.exists():
        raise FileExistsError(f"output exists: {output}; pass --force")
    output.mkdir(parents=True)
    plan = read_plan(plan_path)
    build_package(args, output)
    if getattr(args, "package_only", False):
        # Runtime kernel experiments reuse immutable model libraries/contexts.
        # This directory is an overlay, not a complete stageable adapter.
        return
    build_models(args, output, plan)
    all_artifacts = runtime_shared_libraries(output)
    head_append_names = {
        f"libqnn_{prefix}_{label}.so"
        for prefix in ("tqkv", "tq4")
        for label in ("decode", "prefill_r16", "prefill_r128")
    }
    artifacts = [
        path for path in all_artifacts if path.name not in head_append_names
    ]
    receipt = {
        "schema_version": 1,
        "profile_instrumented": bool(args.profile),
        "plan": {"path": str(plan_path), "sha256": sha256(plan_path)},
        "geometry": {
            "layers": int(plan["model.num_layers"]),
            "query_heads": int(plan["model.num_query_heads"]),
            "kv_heads": int(plan["model.num_kv_heads"]),
            "head_dim": int(plan["model.head_dim"]),
            "capacity_mode": args.kv_capacity,
            "fp16_capacity": capacity_for(plan, "fp16", args.kv_capacity),
            "tq4_capacity": capacity_for(plan, "tq4", args.kv_capacity),
            "row_shapes": [1, 16, 128],
        },
        "contract": {
            "decoder_attention_memory": memory,
            "tq4_layer_append_tensor_properties": "flat_ddr",
            "dispatch": "one_layer_all_heads_one_graph_execute",
            "dispatch_plans": [
                "head-head", "head-layer", "layer-head", "layer-layer",
                "layer-fused",
            ],
            "attention_head_definition": "query_head",
            "layer_append_graph": "one_allhead_encode_append_node_one_graph_execute",
            "kv_access": "current_packed_direct_tiles",
            "graph_kv_tensor_layers": 1,
            "registration_granularity": "per_layer_plane_slice",
            "logical_cache_coverage": "all_layers_all_persistent_planes",
            "registration_lifetime": "adapter_session",
            "invocation_plane_reregistrations": 0,
            "softmax": "online",
            "row_block": 4,
            "kv_head_self_slicing": not bool(args.profile),
            "hvx_math": "qfloat_strict_ieee",
            "scalar_oracle_object": "tq_decode_attention_scalar_oracle_v81.o",
            "scalar_oracle_sha256": sha256(
                output / "tq_decode_attention_scalar_oracle_v81.o"
            ),
            "dense_kv_materialization_bytes": 0,
            "phase5_decoder_resident": {
                "linear_transport": "fp16",
                "workspace": "single_rpcmem_allocation_per_row_shape",
                "hidden_host_roundtrips": 0,
                "cpu_elementwise_fallbacks": 0,
                "invocation_mem_registrations": 0,
                "glue_graph_executes_per_layer": 8,
            },
            "profile_schema": (
                [
                    "schema",
                    "qtimer_hz",
                    "packed_k_load_decode_ticks",
                    "qk_ticks",
                    "softmax_ticks",
                    "packed_v_load_decode_ticks",
                    "pv_ticks",
                    "normalize_ticks",
                    "total_ticks",
                ]
                if args.profile
                else None
            ),
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                ATTENTION_OP,
                APPEND_FP16_OP,
                APPEND_TQ4_OP,
                HEAD_APPEND_FP16_MODEL,
                HEAD_APPEND_TQ4_MODEL,
                ALLHEAD_APPEND_OP,
                FUSED_EA_ATTENTION_OP,
                STATE_EA_ATTENTION_OP,
                TQ4_RAW_KERNEL_HEADER,
                ATTENTION_MODEL,
                LAYER_APPEND_MODEL,
                FUSED_EA_ATTENTION_MODEL,
                DECODER_OP,
                DECODER_MODEL,
            )
        },
        "artifact_sha256": {path.name: sha256(path) for path in artifacts},
        "head_append_artifact_sha256": {
            path.name: sha256(path)
            for path in all_artifacts
            if path.name in head_append_names
        },
    }
    phase4_receipt_path = output / "attention_build_receipt.json"
    phase4_receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    phase5_receipt = {
        "schema_version": 1,
        "status": "BUILD_VERIFIED_NOT_HARDWARE_VALIDATED",
        "phase4_parent_receipt_sha256": sha256(phase4_receipt_path),
        "plan": receipt["plan"],
        "geometry": {
            **receipt["geometry"],
            "hidden_size": int(plan["model.hidden_size"]),
            "intermediate_size": int(plan["model.intermediate_size"]),
            "vocab_size": int(plan["model.vocab_size"]),
        },
        "contract": receipt["contract"]["phase5_decoder_resident"],
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                DECODER_OP,
                DECODER_MODEL,
                DECODER_ADAPTER,
                DECODER_API,
            )
        },
        "artifact_sha256": receipt["artifact_sha256"],
    }
    (output / "decoder_build_receipt.json").write_text(
        json.dumps(phase5_receipt, indent=2, sort_keys=True) + "\n"
    )
    print(f"built Phase-4 attention adapter for {receipt['geometry']} at {output}")


def tensor_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    if (
        reference.shape != candidate.shape
        or not np.isfinite(reference).all()
        or not np.isfinite(candidate).all()
    ):
        raise ValueError(
            "tensor shapes differ or reference/candidate contains non-finite values"
        )
    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    reference64 = reference.astype(np.float64)
    candidate64 = candidate.astype(np.float64)
    ref_energy = max(float(np.sum(reference64 * reference64)), 1.0e-30)
    cand_energy = max(float(np.sum(candidate64 * candidate64)), 1.0e-30)
    max_abs = float(np.max(np.abs(difference)))
    reference_absmax = max(float(np.max(np.abs(reference64))), 1.0e-30)
    return {
        "max_abs": max_abs,
        "normalized_max_abs": max_abs / reference_absmax,
        "relative_rms": float(np.sqrt(np.sum(difference * difference) / ref_energy)),
        "cosine": float(
            np.sum(reference64 * candidate64) / np.sqrt(ref_energy * cand_energy)
        ),
    }


def _require_canonical_htp_append(
    metrics: object, *, expected_calls: int, kv_heads: int, label: str
) -> None:
    """Require the deployment append path used by canonical Phase-4 arms."""

    if not isinstance(metrics, dict):
        raise ValueError(f"{label} metrics document is malformed")
    execution = metrics.get("device_execution")
    append = metrics.get("kv_append_backend")
    if (
        not isinstance(execution, dict)
        or execution.get("kv_commits") != expected_calls
        or execution.get("host_fallback") is not False
        or not isinstance(append, dict)
        or append.get("backend") != "htp"
        or append.get("htp_append_calls") != expected_calls
        or append.get("cpu_append_calls") != 0
        or append.get("adapter_graph_executes")
        != expected_calls * kv_heads * 2
        or append.get("kv_output_staging_copies") != 0
        or append.get("adapter_sessions_created") != 1
        or append.get("adapter_rejected_calls") != 0
        or append.get("host_fallback") is not False
    ):
        raise ValueError(
            f"{label} metrics do not prove the canonical 4B HTP KV append contract"
        )


def compare_outputs(args: argparse.Namespace) -> None:
    reference_dir = args.reference_dir.resolve()
    candidate_dir = args.candidate_dir.resolve()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    model = manifest["model"]
    schedule = manifest["schedule"]
    layers = int(model["num_hidden_layers"])
    query_heads = int(model["num_attention_heads"])
    kv_heads = int(model.get("num_key_value_heads", 0))
    head_dim = int(model["head_dim"])
    hidden_size = int(model["hidden_size"])
    vocab_size = int(model["vocab_size"])
    if reference_dir == candidate_dir:
        raise ValueError("reference and candidate directories must differ")
    patterns = ("*_logits.f32", "*_attention_context.f32", "*_hidden.f32")
    reference_files = {
        path.name for pattern in patterns for path in reference_dir.glob(pattern)
    }
    candidate_files = {
        path.name for pattern in patterns for path in candidate_dir.glob(pattern)
    }
    if reference_files != candidate_files:
        raise ValueError(
            "CPU/HTP evidence file sets differ: "
            f"reference_only={sorted(reference_files - candidate_files)} "
            f"candidate_only={sorted(candidate_files - reference_files)}"
        )
    if args.gate_profile == "smoke":
        decode_steps = int(schedule["decode_steps"])
        steps = ["prefill", *(f"decode_{index:03d}" for index in range(decode_steps))]
        expected_files = {f"{step}_logits.f32" for step in steps}
        expected_files.update(
            f"{step}_layer_{layer:03d}_{suffix}.f32"
            for step in steps
            for layer in range(layers)
            for suffix in ("attention_context", "hidden")
        )
    elif args.gate_profile == "chunk-ppl":
        chunks = int(schedule["chunks"])
        steps = [f"chunk_{index:03d}" for index in range(chunks)]
        expected_files = {f"{step}_logits.f32" for step in steps}
    else:
        if (
            model.get("id") != "Qwen/Qwen3-4B"
            or layers != 36
            or kv_heads != 8
            or int(schedule.get("chunk_size", 0)) != 128
        ):
            raise ValueError(
                "chunk-canary is the Qwen3-4B M=128/36-layer acceptance diagnostic"
            )
        steps = ["chunk_000"]
        expected_files = {"chunk_000_logits.f32"}
    if reference_files != expected_files:
        raise ValueError(
            f"incomplete {args.gate_profile} evidence: "
            f"missing={sorted(expected_files - reference_files)} "
            f"unexpected={sorted(reference_files - expected_files)}"
        )
    files = sorted(reference_files)
    expected_rows_by_step = {
        step: (
            int(schedule["chunk_size"])
            if args.gate_profile in ("chunk-ppl", "chunk-canary")
            else int(schedule["prefill_tokens"])
            if step == "prefill"
            else 1
        )
        for step in steps
    }

    reference_metrics = json.loads(args.reference_metrics.read_text())
    candidate_metrics = json.loads(args.candidate_metrics.read_text())
    if (
        reference_metrics.get("kv_mode") != candidate_metrics.get("kv_mode")
        or reference_metrics.get("kv_store") != "rpcmem"
        or candidate_metrics.get("kv_store") != "rpcmem"
        or reference_metrics.get("kv_capacity")
        != candidate_metrics.get("kv_capacity")
        or reference_metrics.get("kv_append_backend", {}).get("backend")
        != candidate_metrics.get("kv_append_backend", {}).get("backend")
        or reference_metrics.get("attention_backend", {}).get("backend") != "cpu"
        or candidate_metrics.get("attention_backend", {}).get("backend") != "htp"
        or reference_metrics.get("device") != candidate_metrics.get("device")
        or reference_metrics.get("provenance", {}).get("manifest_canonical_sha256")
        != candidate_metrics.get("provenance", {}).get("manifest_canonical_sha256")
        or reference_metrics.get("provenance", {}).get("stage_provenance_sha256")
        != candidate_metrics.get("provenance", {}).get("stage_provenance_sha256")
        or reference_metrics.get("provenance", {}).get("manifest_file_sha256")
        != sha256(manifest_path)
        or candidate_metrics.get("provenance", {}).get("manifest_file_sha256")
        != sha256(manifest_path)
    ):
        raise ValueError(
            "comparison metrics do not isolate CPU vs HTP attention on the same "
            "device, policy, rpcmem backing, append backend and staged artifact"
        )
    reference_numerics = reference_metrics.get("attention_numerics")
    candidate_numerics = candidate_metrics.get("attention_numerics")
    if args.reference_attention_algorithm is not None and (
        not isinstance(reference_numerics, dict)
        or reference_numerics.get("backend") != "cpu"
        or reference_numerics.get("algorithm")
        != args.reference_attention_algorithm
    ):
        raise ValueError(
            "reference metrics do not prove the requested CPU attention algorithm"
        )
    if args.require_shadow_reference is not None and (
        not isinstance(candidate_numerics, dict)
        or candidate_numerics.get("backend") != "htp"
        or candidate_numerics.get("algorithm") != "packed-online"
        or candidate_numerics.get("shadow_reference")
        != args.require_shadow_reference
    ):
        raise ValueError(
            "candidate metrics do not prove the requested HTP/shadow numerics"
        )
    if args.gate_profile == "smoke" and (
        reference_metrics.get("dump_intermediates") is not True
        or candidate_metrics.get("dump_intermediates") is not True
    ):
        raise ValueError("smoke correctness requires intermediate tensor dumps")
    if args.gate_profile == "chunk-canary":
        expected_canary = {
            "profile": "chunk_canary_1",
            "source_profile": "chunk_ppl_128",
            "kv_mode": reference_metrics.get("kv_mode"),
            "chunk_size": 128,
            "chunk_limit": 1,
            "input_tokens": 128,
            "diagnostic_target_count": 127,
            "ppl_eligible": False,
        }
        expected_calls = layers
        for label, metrics_document in (
            ("reference", reference_metrics),
            ("candidate", candidate_metrics),
        ):
            execution = metrics_document.get("device_execution")
            append = metrics_document.get("kv_append_backend")
            attention = metrics_document.get("attention_backend")
            expected_attention_backend = "cpu" if label == "reference" else "htp"
            if (
                metrics_document.get("chunk_limit") != 1
                or metrics_document.get("diagnostic_only") is not True
                or metrics_document.get("ppl_eligible") is not False
                or metrics_document.get("dump_intermediates") is not False
                or not isinstance(execution, dict)
                or execution.get("chunk_canary") != expected_canary
                or "chunk_ppl" in execution
                or execution.get("htp_calls") != layers * 7 + 1
                or execution.get("kv_commits") != expected_calls
                or execution.get("logits_steps") != ["chunk_000"]
                or execution.get("host_fallback") is not False
                or not isinstance(append, dict)
                or append.get("backend") != "htp"
                or append.get("htp_append_calls") != expected_calls
                or append.get("cpu_append_calls") != 0
                or append.get("adapter_graph_executes")
                != expected_calls * kv_heads * 2
                or append.get("kv_output_staging_copies") != 0
                or append.get("adapter_sessions_created") != 1
                or append.get("adapter_rejected_calls") != 0
                or append.get("host_fallback") is not False
                or not isinstance(attention, dict)
                or attention.get("backend") != expected_attention_backend
                or attention.get("htp_attention_calls")
                != (expected_calls if label == "candidate" else 0)
                or attention.get("cpu_attention_calls")
                != (expected_calls if label == "reference" else 0)
                or attention.get("adapter_graph_executes")
                != (expected_calls if label == "candidate" else 0)
                or attention.get("kv_output_staging_copies") != 0
                or attention.get("host_fallback") is not False
            ):
                raise ValueError(
                    f"{label} metrics are not a complete 4B bounded chunk diagnostic"
                )
    if args.gate_profile == "chunk-ppl":
        expected_calls = int(schedule["chunks"]) * layers
        for label, metrics_document in (
            ("reference", reference_metrics),
            ("candidate", candidate_metrics),
        ):
            _require_canonical_htp_append(
                metrics_document,
                expected_calls=expected_calls,
                kv_heads=kv_heads,
                label=label,
            )
    shadow = candidate_metrics.get("attention_shadow")
    shadow_passed: bool | None = None
    if args.gate_profile in ("smoke", "chunk-canary") and (
        not isinstance(shadow, dict)
        or shadow.get("enabled") is not True
        or shadow.get("calls") != layers * len(steps)
        or shadow.get("max_relative_rms_gate")
        != ATTENTION_SHADOW_MAX_RELATIVE_RMS
        or shadow.get("min_cosine_gate") != ATTENTION_SHADOW_MIN_COSINE
        or shadow.get("max_normalized_max_abs_gate")
        != ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS
        or float(shadow.get("worst_relative_rms", float("inf")))
        > ATTENTION_SHADOW_MAX_RELATIVE_RMS
        or float(shadow.get("minimum_cosine", float("-inf")))
        < ATTENTION_SHADOW_MIN_COSINE
        or float(shadow.get("worst_normalized_max_abs", float("inf")))
        > ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS
    ):
        raise ValueError(
            "HTP metrics do not prove the same-invocation CPU-shadow gate"
        )
    if args.gate_profile in ("smoke", "chunk-canary"):
        shadow_passed = True
    if args.require_shadow_sequences is not None:
        coverage = shadow.get("coverage") if isinstance(shadow, dict) else None
        expected_shadow_calls = layers * len(args.require_shadow_sequences)
        if (
            not isinstance(shadow, dict)
            or shadow.get("enabled") is not True
            or shadow.get("calls") != expected_shadow_calls
            or shadow.get("max_relative_rms_gate")
            != ATTENTION_SHADOW_MAX_RELATIVE_RMS
            or shadow.get("min_cosine_gate") != ATTENTION_SHADOW_MIN_COSINE
            or shadow.get("max_normalized_max_abs_gate")
            != ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS
            or float(shadow.get("worst_relative_rms", float("inf")))
            > ATTENTION_SHADOW_MAX_RELATIVE_RMS
            or float(shadow.get("minimum_cosine", float("-inf")))
            < ATTENTION_SHADOW_MIN_COSINE
            or float(shadow.get("worst_normalized_max_abs", float("inf")))
            > ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS
            or not isinstance(coverage, dict)
            or coverage.get("mode") not in ("selected", "auto_selected")
            or coverage.get("reference_algorithm")
            != (args.require_shadow_reference or "packed-online")
            or tuple(coverage.get("requested_sequences", ()))
            != args.require_shadow_sequences
            or tuple(coverage.get("matched_sequences", ()))
            != args.require_shadow_sequences
            or coverage.get("expected_calls") != expected_shadow_calls
            or coverage.get("actual_calls") != expected_shadow_calls
        ):
            raise ValueError(
                "candidate metrics do not prove every requested long-context "
                "same-invocation shadow boundary"
            )
        shadow_passed = True

    def verify_runner_log_binding(
        metrics_document: dict[str, object], metrics_path: Path, *, label: str
    ) -> dict[str, object]:
        provenance = metrics_document.get("provenance")
        descriptor = (
            provenance.get("runner_log") if isinstance(provenance, dict) else None
        )
        if not isinstance(descriptor, dict):
            raise ValueError(f"{label} runner-log binding is missing")
        recorded_path = descriptor.get("path")
        if not isinstance(recorded_path, str) or not recorded_path:
            raise ValueError(f"{label} runner-log path is invalid")
        log_path = Path(recorded_path)
        if not log_path.is_absolute():
            log_path = metrics_path.resolve().parent / log_path
        if (
            log_path.is_symlink()
            or not log_path.is_file()
            or type(descriptor.get("bytes")) is not int
            or descriptor["bytes"] != log_path.stat().st_size
            or descriptor.get("sha256") != sha256(log_path)
        ):
            raise ValueError(f"{label} runner log changed after metrics capture")
        return {
            "path": str(log_path.resolve()),
            "bytes": log_path.stat().st_size,
            "sha256": sha256(log_path),
        }

    reference_runner_log = verify_runner_log_binding(
        reference_metrics, args.reference_metrics, label="reference"
    )
    candidate_runner_log = verify_runner_log_binding(
        candidate_metrics, args.candidate_metrics, label="candidate"
    )
    if args.gate_profile == "chunk-ppl":
        for label, metrics_document, runner_log in (
            ("reference", reference_metrics, reference_runner_log),
            ("candidate", candidate_metrics, candidate_runner_log),
        ):
            parsed_attention = _parse_canonical_4b_attention_summary(
                Path(str(runner_log["path"])).read_text(),
                manifest,
                metrics_document,
                expected_backend="cpu" if label == "reference" else "htp",
                expected_cpu_algorithm=(
                    (args.reference_attention_algorithm or "two-pass")
                    if label == "reference"
                    else "packed-online"
                ),
            )
            recorded_attention = metrics_document.get("attention_backend")
            if not isinstance(recorded_attention, dict) or any(
                recorded_attention.get(key) != value
                for key, value in parsed_attention.items()
            ):
                raise ValueError(
                    f"{label} attention receipt differs from exact raw-log counters"
                )

    def verify_metrics_artifacts(
        metrics_document: dict[str, object], directory: Path, *, label: str
    ) -> None:
        expected_intermediates = {
            name
            for name in expected_files
            if name.endswith("_attention_context.f32")
            or name.endswith("_hidden.f32")
        }
        recorded_intermediates = metrics_document.get("intermediate_artifacts", {})
        if expected_intermediates:
            if not isinstance(recorded_intermediates, dict) or set(
                recorded_intermediates
            ) != expected_intermediates:
                raise ValueError(f"{label} intermediate artifact inventory is incomplete")
            for name in sorted(expected_intermediates):
                record = recorded_intermediates[name]
                path = directory / name
                if (
                    not isinstance(record, dict)
                    or type(record.get("bytes")) is not int
                    or record["bytes"] != path.stat().st_size
                    or record.get("sha256") != sha256(path)
                ):
                    raise ValueError(f"{label} intermediate artifact changed: {name}")
        outputs = metrics_document.get("outputs")
        if not isinstance(outputs, dict) or set(outputs) != set(steps):
            raise ValueError(f"{label} logits artifact inventory is incomplete")
        for step in steps:
            name = f"{step}_logits.f32"
            record = outputs[step]
            path = directory / name
            if (
                not isinstance(record, dict)
                or record.get("path") != name
                or type(record.get("bytes")) is not int
                or record["bytes"] != path.stat().st_size
                or record.get("sha256") != sha256(path)
            ):
                raise ValueError(f"{label} logits artifact changed: {name}")

    verify_metrics_artifacts(reference_metrics, reference_dir, label="reference")
    verify_metrics_artifacts(candidate_metrics, candidate_dir, label="candidate")
    results: dict[str, dict[str, float | int]] = {}
    argmax_matches = 0
    logits_rows = 0
    for name in files:
        candidate_path = candidate_dir / name
        if not candidate_path.is_file():
            raise FileNotFoundError(candidate_path)
        reference = np.fromfile(reference_dir / name, dtype=np.float32)
        candidate = np.fromfile(candidate_path, dtype=np.float32)
        metrics = tensor_metrics(reference, candidate)
        if name.endswith("_attention_context.f32"):
            width = query_heads * head_dim
        elif name.endswith("_hidden.f32"):
            width = hidden_size
        else:
            width = vocab_size
        if reference.size % width != 0:
            raise ValueError(f"{name} has invalid flattened shape for width {width}")
        step = next((value for value in steps if name.startswith(value + "_")), None)
        if step is None:
            raise ValueError(f"cannot derive the execution step for {name}")
        expected_rows = expected_rows_by_step[step]
        if reference.size != expected_rows * width:
            raise ValueError(
                f"{name} has {reference.size // width} rows, expected {expected_rows}"
            )
        reference_rows = reference.reshape(-1, width)
        candidate_rows = candidate.reshape(-1, width)
        row_results = [
            tensor_metrics(reference_rows[row], candidate_rows[row])
            for row in range(reference_rows.shape[0])
        ]
        metrics["worst_row_relative_rms"] = max(
            float(item["relative_rms"]) for item in row_results
        )
        metrics["worst_row_cosine"] = min(
            float(item["cosine"]) for item in row_results
        )
        metrics["worst_row_max_abs"] = max(
            float(item["max_abs"]) for item in row_results
        )
        metrics["worst_row_normalized_max_abs"] = max(
            float(item["normalized_max_abs"]) for item in row_results
        )
        if name.endswith("_attention_context.f32"):
            reference_heads = reference.reshape(-1, query_heads, head_dim)
            candidate_heads = candidate.reshape(-1, query_heads, head_dim)
            head_results = [
                tensor_metrics(reference_heads[row, head], candidate_heads[row, head])
                for row in range(reference_heads.shape[0])
                for head in range(query_heads)
            ]
            metrics["worst_row_head_relative_rms"] = max(
                float(item["relative_rms"]) for item in head_results
            )
            metrics["worst_row_head_cosine"] = min(
                float(item["cosine"]) for item in head_results
            )
            metrics["worst_row_head_max_abs"] = max(
                float(item["max_abs"]) for item in head_results
            )
            metrics["worst_row_head_normalized_max_abs"] = max(
                float(item["normalized_max_abs"]) for item in head_results
            )
        if name.endswith("_logits.f32"):
            reference_rows = reference.reshape(-1, vocab_size)
            candidate_rows = candidate.reshape(-1, vocab_size)
            row_matches = np.argmax(reference_rows, axis=1) == np.argmax(
                candidate_rows, axis=1
            )
            matched_rows = int(np.count_nonzero(row_matches))
            metrics["argmax_matches"] = matched_rows
            metrics["argmax_rows"] = int(row_matches.size)
            metrics["argmax_rate"] = matched_rows / int(row_matches.size)
            argmax_matches += matched_rows
            logits_rows += int(row_matches.size)
        results[name] = metrics
    worst_rel = max(
        float(item.get("worst_row_head_relative_rms", item["worst_row_relative_rms"]))
        for item in results.values()
    )
    worst_cos = min(
        float(item.get("worst_row_head_cosine", item["worst_row_cosine"]))
        for item in results.values()
    )
    argmax_rate = argmax_matches / logits_rows if logits_rows else 1.0
    worst_normalized_abs = max(
        float(
            item.get(
                "worst_row_head_normalized_max_abs",
                item["worst_row_normalized_max_abs"],
            )
        )
        for item in results.values()
    )
    passed = (
        worst_rel <= args.max_relative_rms
        and worst_cos >= args.min_cosine
        and argmax_rate >= args.min_argmax_rate
        and worst_normalized_abs <= args.max_normalized_absolute_error
    )
    worst_abs = max(
        float(item.get("worst_row_head_max_abs", item["worst_row_max_abs"]))
        for item in results.values()
    )
    if args.max_absolute_error is not None:
        passed = passed and worst_abs <= args.max_absolute_error
    cache_byte_exact: bool | None = None
    if args.reference_cache is not None or args.candidate_cache is not None:
        if args.reference_cache is None or args.candidate_cache is None:
            raise ValueError("both --reference-cache and --candidate-cache are required")
        cache_byte_exact = (
            args.reference_cache.stat().st_size == args.candidate_cache.stat().st_size
            and sha256(args.reference_cache) == sha256(args.candidate_cache)
        )
        if args.require_cache_byte_exact:
            passed = passed and cache_byte_exact
    elif args.require_cache_byte_exact:
        raise ValueError(
            "--require-cache-byte-exact requires both reference and candidate caches"
        )
    report = {
        "schema_version": 1,
        "comparison": "same_policy_cpu_vs_htp_end_to_end_propagation",
        "enforcement": "diagnostic" if args.diagnostic_only else "gate",
        "gate_profile": args.gate_profile,
        "model": {
            "id": model["id"],
            "revision": model["revision"],
            "layers": layers,
            "query_heads": query_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
        },
        "deployment": {
            "kv_policy": reference_metrics["kv_mode"],
            "kv_store": "rpcmem",
            "kv_capacity": reference_metrics["kv_capacity"],
            "kv_append_backend": reference_metrics["kv_append_backend"][
                "backend"
            ],
            "reference_attention_backend": "cpu",
            "candidate_attention_backend": "htp",
            "reference_attention_algorithm": (
                reference_numerics.get("algorithm")
                if isinstance(reference_numerics, dict)
                else None
            ),
            "candidate_attention_algorithm": (
                candidate_numerics.get("algorithm")
                if isinstance(candidate_numerics, dict)
                else None
            ),
        },
        "reference_dir": str(reference_dir),
        "candidate_dir": str(candidate_dir),
        "thresholds": {
            "max_relative_rms": args.max_relative_rms,
            "min_cosine": args.min_cosine,
            "min_argmax_rate": args.min_argmax_rate,
            "max_absolute_error": args.max_absolute_error,
            "max_normalized_absolute_error": args.max_normalized_absolute_error,
            "require_cache_byte_exact": args.require_cache_byte_exact,
        },
        "summary": {
            "same_invocation_shadow_passed": shadow_passed,
            "same_invocation_shadow": shadow,
            "worst_max_abs": worst_abs,
            "worst_normalized_max_abs": worst_normalized_abs,
            "worst_relative_rms": worst_rel,
            "worst_cosine": worst_cos,
            "argmax_rate": argmax_rate,
            "cache_byte_exact": cache_byte_exact,
            "passed": passed,
        },
        "evidence": {
            "reference_metrics": {
                "path": str(args.reference_metrics.resolve()),
                "sha256": sha256(args.reference_metrics),
            },
            "reference_runner_log": reference_runner_log,
            "candidate_metrics": {
                "path": str(args.candidate_metrics.resolve()),
                "sha256": sha256(args.candidate_metrics),
            },
            "candidate_runner_log": candidate_runner_log,
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256(manifest_path),
            },
        },
        "tensors": results,
    }
    if args.gate_profile == "chunk-canary":
        candidate_attention = candidate_metrics["attention_backend"]
        report.update(
            {
                "ppl_eligible": False,
                "diagnostic_target_count": 127,
                "chunk_limit": 1,
                "registration": {
                    "granularity": "per_layer_plane_slice",
                    "logical_coverage": "all_layers_all_persistent_planes",
                    "lifetime": "adapter_session",
                    "persistent_mem_registrations": candidate_attention[
                        "adapter_persistent_mem_registrations"
                    ],
                    "invocation_plane_reregistrations": candidate_attention[
                        "adapter_plane_reregistrations"
                    ],
                },
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if not passed and not args.diagnostic_only:
        raise SystemExit("Phase-4 CPU/HTP implementation-correctness gate failed")


_PROFILE_QTIMER_HZ = 19_200_000
_PROFILE_STAGE_NAMES = (
    "packed_k_load_decode",
    "qk",
    "softmax",
    "packed_v_load_decode",
    "pv",
    "normalize",
    "total",
)
_PROFILE_RE = re.compile(
    r"PHASE4_ATTENTION_DSP_PROFILE backend=htp collect_performance=(\d+) "
    r"schema=(\d+) qtimer_hz=(\d+) packed_k_load_decode_ticks=(\d+) "
    r"qk_ticks=(\d+) softmax_ticks=(\d+) packed_v_load_decode_ticks=(\d+) "
    r"pv_ticks=(\d+) normalize_ticks=(\d+) total_ticks=(\d+) pid=(\d+)"
)
_SEQUENCE_BUCKET_RE = re.compile(
    r"PHASE4_ATTENTION_SEQUENCE_BUCKET backend=htp sequence_length=(\d+) "
    r"calls=(\d+) execute_ns=(\d+) total_ns=(\d+) schema=(\d+) "
    r"qtimer_hz=(\d+) packed_k_load_decode_ticks=(\d+) qk_ticks=(\d+) "
    r"softmax_ticks=(\d+) packed_v_load_decode_ticks=(\d+) pv_ticks=(\d+) "
    r"normalize_ticks=(\d+) total_ticks=(\d+) pid=(\d+)"
)
_ATTENTION_SUMMARY_RE = re.compile(
    r"ATTENTION_BACKEND_SUMMARY backend=htp htp_attention_calls=(\d+) "
    r"cpu_attention_calls=(\d+) adapter_graph_executes=(\d+) "
    r"adapter_input_copies=(\d+) adapter_input_copy_bytes=(\d+) "
    r"adapter_output_copies=(\d+) adapter_output_copy_bytes=(\d+) "
    r"kv_output_staging_copies=(\d+) adapter_sessions_created=(\d+) "
    r"adapter_persistent_mem_registrations=(\d+) "
    r"adapter_plane_reregistrations=(\d+) adapter_rejected_calls=(\d+) "
    r"dispatch=(\S+) dense_kv_materialization_bytes=(\d+) "
    r"host_fallback=(\d+) pid=(\d+)"
)
_CANONICAL_ATTENTION_SUMMARY_RE = re.compile(
    r"ATTENTION_BACKEND_SUMMARY backend=(cpu|htp) "
    r"htp_attention_calls=(\d+) cpu_attention_calls=(\d+) "
    r"adapter_graph_executes=(\d+) adapter_input_copies=(\d+) "
    r"adapter_input_copy_bytes=(\d+) adapter_output_copies=(\d+) "
    r"adapter_output_copy_bytes=(\d+) kv_output_staging_copies=(\d+) "
    r"adapter_sessions_created=(\d+) adapter_persistent_mem_registrations=(\d+) "
    r"adapter_plane_reregistrations=(\d+) adapter_rejected_calls=(\d+) "
    r"dispatch=(\S+) dense_kv_materialization_bytes=(\d+) "
    r"host_fallback=(\d+) pid=(\d+)"
)
_CANONICAL_KV_APPEND_SUMMARY_RE = re.compile(
    r"KV_APPEND_BACKEND_SUMMARY backend=(cpu|htp) "
    r"htp_append_calls=(\d+) cpu_append_calls=(\d+) "
    r"cpu_attention_calls=(\d+) htp_attention_calls=(\d+) "
    r"adapter_graph_executes=(\d+) adapter_input_copies=(\d+) "
    r"adapter_input_copy_bytes=(\d+) kv_output_staging_copies=(\d+) "
    r"adapter_sessions_created=(\d+) adapter_persistent_mem_registrations=(\d+) "
    r"adapter_transient_mem_registrations=(\d+) adapter_rejected_calls=(\d+) "
    r"host_fallback=(\d+) pid=(\d+)"
)
_CANONICAL_ATTENTION_NUMERICS_RE = re.compile(
    r"ATTENTION_NUMERICS backend=(cpu|htp) "
    r"algorithm=(two-pass|packed-online) "
    r"cpu_control_algorithm=(two-pass|packed-online) "
    r"shadow_reference=(none|two-pass|packed-online) pid=(\d+)"
)
_CANONICAL_SHADOW_SUMMARY_RE = re.compile(
    r"ATTENTION_SHADOW_SUMMARY enabled=(0|1) calls=(\d+) "
    r"worst_relative_rms=([0-9eE+.-]+) minimum_cosine=([0-9eE+.-]+) "
    r"worst_normalized_max_abs=([0-9eE+.-]+) worst_max_abs=([0-9eE+.-]+) "
    r"max_relative_rms_gate=0\.0002 min_cosine_gate=0\.999999 "
    r"max_normalized_max_abs_gate=0\.00005 pid=(\d+)"
)
_CANONICAL_SHADOW_COVERAGE_RE = re.compile(
    r"ATTENTION_SHADOW_COVERAGE mode=(disabled|auto|selected|auto_selected) "
    r"reference=(two-pass|packed-online) requested_sequences=(\S+) "
    r"matched_sequences=(\S+) expected_calls=(\d+) actual_calls=(\d+) "
    r"pid=(\d+)"
)
_CANONICAL_SHADOW_DETAIL_RE = re.compile(
    r"ATTENTION_SHADOW step=(chunk_\d{3}) layer=(\d+) "
    r"sequence_length=(\d+) reference_algorithm=(two-pass|packed-online) "
    r"relative_rms=([0-9eE+.-]+) cosine=([0-9eE+.-]+) "
    r"normalized_max_abs=([0-9eE+.-]+) max_abs=([0-9eE+.-]+) pid=(\d+)"
)
_ATTENTION_TIMING_RE = re.compile(
    r"ATTENTION_BACKEND_TIMING backend=htp execute_ns=(\d+) "
    r"input_copy_ns=(\d+) transform_copy_ns=(\d+) output_copy_ns=(\d+) "
    r"mem_register_ns=(\d+) total_ns=(\d+) pid=(\d+)"
)
_FULL_MODEL_MODE_RE = re.compile(
    r"FULL_MODEL_MODE kv_mode=(fp16|tq4-lm-wht) "
    r"token_mode=(teacher|greedy) decode_steps=(\d+) "
    r"dump_intermediates=([01]) "
    r"(?:cpu_attention_algorithm=(two-pass|packed-online) "
    r"attention_shadow_reference=(two-pass|packed-online) "
    r"attention_shadow_sequences=(\S+) )?"
    r"input_ids=(\S+) output_dir=(\S+) cache_path=(\S+) pid=(\d+)"
)


def _parse_canonical_4b_attention_summary(
    log_text: str,
    manifest: dict[str, object],
    metrics: dict[str, object],
    *,
    expected_backend: str,
    expected_cpu_algorithm: str | None = None,
) -> dict[str, object]:
    """Re-derive every canonical 4B attention counter from the raw log.

    This deliberately does not trust the metrics receipt for PID, registration
    counts, or client-copy accounting.  The exact values follow from the fixed
    Qwen3-4B chunk-128 geometry and the current per-layer-plane adapter ABI.
    """

    model = _require_mapping(manifest.get("model"), "manifest.model")
    schedule = _require_mapping(manifest.get("schedule"), "manifest.schedule")
    execution = _require_mapping(
        metrics.get("device_execution"), "metrics.device_execution"
    )
    layers = int(model.get("num_hidden_layers", 0))
    query_heads = int(model.get("num_attention_heads", 0))
    kv_heads = int(model.get("num_key_value_heads", 0))
    head_dim = int(model.get("head_dim", 0))
    chunks = int(schedule.get("chunks", 0))
    chunk_size = int(schedule.get("chunk_size", 0))
    if expected_cpu_algorithm is None:
        expected_cpu_algorithm = (
            "packed-online" if expected_backend == "htp" else "two-pass"
        )
    if (
        model.get("id") != "Qwen/Qwen3-4B"
        or layers != 36
        or query_heads != 32
        or kv_heads != 8
        or head_dim != 128
        or schedule.get("kind") != "chunk_ppl_128"
        or chunks != 8
        or chunk_size != 128
        or int(schedule.get("input_tokens", 0)) != chunks * chunk_size
        or expected_backend not in ("cpu", "htp")
        or expected_cpu_algorithm not in ("two-pass", "packed-online")
    ):
        raise ValueError("canonical Phase-4 parser requires the fixed 4B chunk-128 workload")

    pid_lines = [
        line for line in log_text.splitlines() if line.startswith("FULL_MODEL_PID ")
    ]
    if len(pid_lines) != 1:
        raise ValueError("canonical Phase-4 log must contain exactly one PID marker")
    pid_match = re.fullmatch(r"FULL_MODEL_PID pid=(\d+)", pid_lines[0])
    if pid_match is None:
        raise ValueError("canonical Phase-4 PID marker is malformed")
    pid = int(pid_match.group(1))
    if execution.get("pid") != pid:
        raise ValueError("canonical Phase-4 attention summary uses another PID")

    match = _one_profile_marker(
        log_text, "ATTENTION_BACKEND_SUMMARY", _CANONICAL_ATTENTION_SUMMARY_RE
    )
    values = [int(value) if value.isdigit() else value for value in match.groups()]
    (
        observed_backend,
        htp_calls,
        cpu_calls,
        executes,
        input_copies,
        input_bytes,
        output_copies,
        output_bytes,
        staging,
        sessions,
        persistent_regs,
        plane_reregistrations,
        rejected,
        dispatch,
        dense_bytes,
        fallback,
        summary_pid,
    ) = values
    calls = layers * chunks
    policy = metrics.get("kv_mode")
    if policy not in ("fp16", "tq4-lm-wht"):
        raise ValueError("canonical Phase-4 metrics carry an unsupported KV policy")
    query_bytes_per_call = chunk_size * query_heads * head_dim * 4
    tq4 = policy == "tq4-lm-wht"
    # CURRENT_PACKED TQ4 sends K/V signs_in, signs_out, and 16-entry
    # codebooks.  The three int32 graph scalars are one additional transfer.
    transform_bytes_per_call = (4 * head_dim + 2 * 16) * 4 if tq4 else 0

    # Phase-4 A/B/C all use the same HTP append path.  Re-derive its complete
    # raw-log contract here rather than trusting only the generated metrics
    # JSON: this prevents a spliced CPU-append or wrong-PID summary from being
    # accepted as the common experimental control.
    append_match = _one_profile_marker(
        log_text, "KV_APPEND_BACKEND_SUMMARY", _CANONICAL_KV_APPEND_SUMMARY_RE
    )
    append_values = [
        int(value) if value.isdigit() else value
        for value in append_match.groups()
    ]
    (
        append_backend,
        append_htp_calls,
        append_cpu_calls,
        append_cpu_attention_calls,
        append_htp_attention_calls,
        append_executes,
        append_input_copies,
        append_input_bytes,
        append_staging,
        append_sessions,
        append_persistent_regs,
        append_transient_regs,
        append_rejected,
        append_fallback,
        append_pid,
    ) = append_values
    append_transform_copies_per_call = 6 if tq4 else 0
    append_payload_bytes_per_call = chunk_size * kv_heads * head_dim * 2 * 4
    expected_append = {
        "backend": "htp",
        "htp_append_calls": calls,
        "cpu_append_calls": 0,
        "cpu_attention_calls": calls if expected_backend == "cpu" else 0,
        "htp_attention_calls": calls if expected_backend == "htp" else 0,
        "adapter_graph_executes": calls * kv_heads * 2,
        "adapter_input_copies": calls
        * (kv_heads * 2 + append_transform_copies_per_call),
        "adapter_input_copy_bytes": calls
        * (append_payload_bytes_per_call + transform_bytes_per_call),
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1,
        "adapter_persistent_mem_registrations": 7 if tq4 else 1,
        "adapter_transient_mem_registrations": calls
        * kv_heads
        * (4 if tq4 else 2),
        "adapter_rejected_calls": 0,
        "host_fallback": False,
        "pid": pid,
    }
    observed_append = {
        "backend": append_backend,
        "htp_append_calls": append_htp_calls,
        "cpu_append_calls": append_cpu_calls,
        "cpu_attention_calls": append_cpu_attention_calls,
        "htp_attention_calls": append_htp_attention_calls,
        "adapter_graph_executes": append_executes,
        "adapter_input_copies": append_input_copies,
        "adapter_input_copy_bytes": append_input_bytes,
        "kv_output_staging_copies": append_staging,
        "adapter_sessions_created": append_sessions,
        "adapter_persistent_mem_registrations": append_persistent_regs,
        "adapter_transient_mem_registrations": append_transient_regs,
        "adapter_rejected_calls": append_rejected,
        "host_fallback": bool(append_fallback),
        "pid": append_pid,
    }
    recorded_append = metrics.get("kv_append_backend")
    append_mismatched = {
        key: (observed_append[key], value)
        for key, value in expected_append.items()
        if observed_append[key] != value
    }
    if (
        append_mismatched
        or not isinstance(recorded_append, dict)
        or any(
            recorded_append.get(key) != value
            for key, value in observed_append.items()
            if key != "pid"
        )
    ):
        raise ValueError(
            "canonical Phase-4 HTP append raw-log contract differs: "
            f"{append_mismatched}"
        )

    expected = {
        "backend": expected_backend,
        "htp_attention_calls": calls if expected_backend == "htp" else 0,
        "cpu_attention_calls": calls if expected_backend == "cpu" else 0,
        "adapter_graph_executes": calls if expected_backend == "htp" else 0,
        "adapter_input_copies": (
            calls * (8 if tq4 else 2) if expected_backend == "htp" else 0
        ),
        "adapter_input_copy_bytes": (
            calls * (query_bytes_per_call + transform_bytes_per_call + 12)
            if expected_backend == "htp"
            else 0
        ),
        "adapter_output_copies": calls if expected_backend == "htp" else 0,
        "adapter_output_copy_bytes": (
            calls * query_bytes_per_call if expected_backend == "htp" else 0
        ),
        "kv_output_staging_copies": 0,
        "adapter_sessions_created": 1 if expected_backend == "htp" else 0,
        "adapter_persistent_mem_registrations": (
            (layers * (4 if tq4 else 2) + (11 if tq4 else 5))
            if expected_backend == "htp"
            else 0
        ),
        "adapter_plane_reregistrations": 0,
        "adapter_rejected_calls": 0,
        "dispatch": (
            "one_layer_all_heads" if expected_backend == "htp" else "cpu_reference"
        ),
        "dense_kv_materialization_bytes": 0,
        "host_fallback": False,
    }
    observed = {
        "backend": observed_backend,
        "htp_attention_calls": htp_calls,
        "cpu_attention_calls": cpu_calls,
        "adapter_graph_executes": executes,
        "adapter_input_copies": input_copies,
        "adapter_input_copy_bytes": input_bytes,
        "adapter_output_copies": output_copies,
        "adapter_output_copy_bytes": output_bytes,
        "kv_output_staging_copies": staging,
        "adapter_sessions_created": sessions,
        "adapter_persistent_mem_registrations": persistent_regs,
        "adapter_plane_reregistrations": plane_reregistrations,
        "adapter_rejected_calls": rejected,
        "dispatch": dispatch,
        "dense_kv_materialization_bytes": dense_bytes,
        "host_fallback": bool(fallback),
    }
    mismatched = {
        key: (observed[key], value)
        for key, value in expected.items()
        if observed[key] != value
    }
    if summary_pid != pid:
        mismatched["pid"] = (summary_pid, pid)
    if execution.get("kv_commits") != calls:
        mismatched["device_execution.kv_commits"] = (
            execution.get("kv_commits"),
            calls,
        )
    if mismatched:
        raise ValueError(
            f"canonical Phase-4 attention counters differ: {mismatched}"
        )

    numerics_match = _one_profile_marker(
        log_text, "ATTENTION_NUMERICS", _CANONICAL_ATTENTION_NUMERICS_RE
    )
    (
        numerics_backend,
        algorithm,
        cpu_control_algorithm,
        shadow_reference,
        numerics_pid_text,
    ) = numerics_match.groups()
    expected_numerics = {
        "backend": expected_backend,
        "algorithm": (
            "packed-online" if expected_backend == "htp" else expected_cpu_algorithm
        ),
        "cpu_control_algorithm": expected_cpu_algorithm,
        "shadow_reference": "packed-online" if expected_backend == "htp" else "none",
    }
    observed_numerics = {
        "backend": numerics_backend,
        "algorithm": algorithm,
        "cpu_control_algorithm": cpu_control_algorithm,
        "shadow_reference": shadow_reference,
    }
    if (
        int(numerics_pid_text) != pid
        or observed_numerics != expected_numerics
        or metrics.get("attention_numerics") != observed_numerics
    ):
        raise ValueError(
            "canonical Phase-4 numerical algorithm marker differs from its "
            "tagged CPU control / HTP-packed-online experiment contract"
        )

    shadow_summary_lines = [
        line
        for line in log_text.splitlines()
        if line.startswith("ATTENTION_SHADOW_SUMMARY ")
    ]
    shadow_coverage_lines = [
        line
        for line in log_text.splitlines()
        if line.startswith("ATTENTION_SHADOW_COVERAGE ")
    ]
    shadow_detail_lines = [
        line
        for line in log_text.splitlines()
        if line.startswith("ATTENTION_SHADOW ")
    ]
    if expected_backend == "cpu":
        if (
            shadow_summary_lines
            or shadow_coverage_lines
            or shadow_detail_lines
            or metrics.get("attention_shadow") is not None
        ):
            raise ValueError("canonical CPU attention run must not claim HTP shadow evidence")
        return observed

    coverage_match = _one_profile_marker(
        log_text,
        "ATTENTION_SHADOW_COVERAGE",
        _CANONICAL_SHADOW_COVERAGE_RE,
    )
    (
        coverage_mode,
        coverage_reference,
        requested_sequences,
        matched_sequences,
        expected_shadow_calls_text,
        actual_shadow_calls_text,
        coverage_pid_text,
    ) = coverage_match.groups()
    required_sequence_values = list(range(128, 1025, 128))
    required_sequences = ",".join(str(value) for value in required_sequence_values)
    expected_shadow_calls = layers * len(required_sequence_values)
    coverage = {
        "mode": coverage_mode,
        "reference_algorithm": coverage_reference,
        "requested_sequences": required_sequence_values,
        "matched_sequences": required_sequence_values,
        "expected_calls": expected_shadow_calls,
        "actual_calls": expected_shadow_calls,
    }
    if (
        coverage_mode != "selected"
        or coverage_reference != "packed-online"
        or requested_sequences != required_sequences
        or matched_sequences != required_sequences
        or int(expected_shadow_calls_text) != expected_shadow_calls
        or int(actual_shadow_calls_text) != expected_shadow_calls
        or int(coverage_pid_text) != pid
    ):
        raise ValueError(
            "canonical Phase-4 HTP shadow does not cover every required long-context boundary"
        )

    shadow_match = _one_profile_marker(
        log_text, "ATTENTION_SHADOW_SUMMARY", _CANONICAL_SHADOW_SUMMARY_RE
    )
    (
        enabled_text,
        shadow_calls_text,
        relative_rms_text,
        cosine_text,
        normalized_abs_text,
        max_abs_text,
        shadow_pid_text,
    ) = shadow_match.groups()
    shadow = {
        "enabled": enabled_text == "1",
        "calls": int(shadow_calls_text),
        "worst_relative_rms": float(relative_rms_text),
        "minimum_cosine": float(cosine_text),
        "worst_normalized_max_abs": float(normalized_abs_text),
        "worst_max_abs": float(max_abs_text),
        "max_relative_rms_gate": ATTENTION_SHADOW_MAX_RELATIVE_RMS,
        "min_cosine_gate": ATTENTION_SHADOW_MIN_COSINE,
        "max_normalized_max_abs_gate": ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS,
        "coverage": coverage,
    }
    details: dict[tuple[str, int, int], tuple[float, float, float, float]] = {}
    for line in shadow_detail_lines:
        detail_match = _CANONICAL_SHADOW_DETAIL_RE.fullmatch(line)
        if detail_match is None:
            raise ValueError("canonical Phase-4 shadow detail marker is malformed")
        (
            detail_step,
            detail_layer_text,
            detail_sequence_text,
            detail_reference,
            detail_rel_text,
            detail_cosine_text,
            detail_normalized_text,
            detail_max_abs_text,
            detail_pid_text,
        ) = detail_match.groups()
        detail_layer = int(detail_layer_text)
        detail_sequence = int(detail_sequence_text)
        detail_values = (
            float(detail_rel_text),
            float(detail_cosine_text),
            float(detail_normalized_text),
            float(detail_max_abs_text),
        )
        key = (detail_step, detail_layer, detail_sequence)
        if (
            key in details
            or detail_reference != "packed-online"
            or int(detail_pid_text) != pid
            or not all(math.isfinite(value) for value in detail_values)
            or detail_values[0] < 0.0
            or detail_values[0] > ATTENTION_SHADOW_MAX_RELATIVE_RMS
            or detail_values[1] < ATTENTION_SHADOW_MIN_COSINE
            or detail_values[1] > 1.000001
            or detail_values[2] < 0.0
            or detail_values[2] > ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS
            or detail_values[3] < 0.0
        ):
            raise ValueError("canonical Phase-4 shadow detail marker violates its gate")
        details[key] = detail_values
    expected_detail_keys = {
        (f"chunk_{chunk:03d}", layer, (chunk + 1) * chunk_size)
        for chunk in range(chunks)
        for layer in range(layers)
    }
    if set(details) != expected_detail_keys:
        missing = sorted(expected_detail_keys - set(details))[:3]
        unexpected = sorted(set(details) - expected_detail_keys)[:3]
        raise ValueError(
            "canonical Phase-4 shadow detail does not prove the 8x36 Cartesian "
            f"product: missing={missing} unexpected={unexpected}"
        )
    detail_values = list(details.values())
    reconciled = (
        max(value[0] for value in detail_values),
        min(value[1] for value in detail_values),
        max(value[2] for value in detail_values),
        max(value[3] for value in detail_values),
    )
    recorded_shadow = metrics.get("attention_shadow")
    shadow_values = (
        float(relative_rms_text),
        float(cosine_text),
        float(normalized_abs_text),
        float(max_abs_text),
    )
    if (
        enabled_text != "1"
        or int(shadow_calls_text) != expected_shadow_calls
        or int(shadow_pid_text) != pid
        or not all(math.isfinite(value) for value in shadow_values)
        or shadow_values != reconciled
        or float(relative_rms_text) < 0.0
        or float(relative_rms_text) > ATTENTION_SHADOW_MAX_RELATIVE_RMS
        or float(cosine_text) < ATTENTION_SHADOW_MIN_COSINE
        or float(cosine_text) > 1.000001
        or float(normalized_abs_text) < 0.0
        or float(normalized_abs_text) > ATTENTION_SHADOW_MAX_NORMALIZED_MAX_ABS
        or float(max_abs_text) < 0.0
        or not isinstance(recorded_shadow, dict)
        or recorded_shadow != shadow
    ):
        raise ValueError("canonical Phase-4 long-context CPU-shadow gate failed")
    return observed


def _one_profile_marker(
    log_text: str, prefix: str, pattern: re.Pattern[str]
) -> re.Match[str]:
    lines = [line for line in log_text.splitlines() if line.startswith(prefix + " ")]
    if len(lines) != 1:
        raise ValueError(f"expected exactly one {prefix} marker")
    match = pattern.fullmatch(lines[0])
    if match is None:
        raise ValueError(f"malformed {prefix} marker")
    return match


def _profile_stage_values(ticks: list[int], frequency: int) -> dict[str, dict[str, float | int]]:
    return {
        name: {
            "ticks": value,
            "ns": value * 1_000_000_000 / frequency,
        }
        for name, value in zip(_PROFILE_STAGE_NAMES, ticks, strict=True)
    }


def _require_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _parse_attention_summary(
    log_text: str,
    *,
    expected_calls: int,
    expected_pid: int,
    expected_persistent_registrations: int,
) -> dict[str, object]:
    match = _one_profile_marker(
        log_text, "ATTENTION_BACKEND_SUMMARY", _ATTENTION_SUMMARY_RE
    )
    values = [int(value) if value.isdigit() else value for value in match.groups()]
    (
        htp_calls,
        cpu_calls,
        executes,
        input_copies,
        input_bytes,
        output_copies,
        output_bytes,
        staging,
        sessions,
        persistent_regs,
        plane_reregistrations,
        rejected,
        dispatch,
        dense_bytes,
        fallback,
        pid,
    ) = values
    result = {
        "backend": "htp",
        "htp_attention_calls": htp_calls,
        "cpu_attention_calls": cpu_calls,
        "adapter_graph_executes": executes,
        "adapter_input_copies": input_copies,
        "adapter_input_copy_bytes": input_bytes,
        "adapter_output_copies": output_copies,
        "adapter_output_copy_bytes": output_bytes,
        "kv_output_staging_copies": staging,
        "adapter_sessions_created": sessions,
        "adapter_persistent_mem_registrations": persistent_regs,
        "adapter_plane_reregistrations": plane_reregistrations,
        "adapter_rejected_calls": rejected,
        "dispatch": dispatch,
        "dense_kv_materialization_bytes": dense_bytes,
        "host_fallback": bool(fallback),
    }
    if (
        pid != expected_pid
        or htp_calls != expected_calls
        or cpu_calls != 0
        or executes != expected_calls
        or input_copies < expected_calls
        or input_bytes <= 0
        or output_copies != expected_calls
        or output_bytes <= 0
        or staging != 0
        or sessions != 1
        or persistent_regs != expected_persistent_registrations
        or plane_reregistrations != 0
        or rejected != 0
        or dispatch != "one_layer_all_heads"
        or dense_bytes != 0
        or fallback != 0
    ):
        raise ValueError("Phase-4 attention summary violates the fused HTP contract")
    return result


def _parse_attention_timing(log_text: str, *, expected_pid: int) -> dict[str, int]:
    match = _one_profile_marker(
        log_text, "ATTENTION_BACKEND_TIMING", _ATTENTION_TIMING_RE
    )
    (
        execute_ns,
        input_copy_ns,
        transform_copy_ns,
        output_copy_ns,
        mem_register_ns,
        total_ns,
        pid,
    ) = (int(value) for value in match.groups())
    if (
        pid != expected_pid
        or execute_ns <= 0
        or input_copy_ns <= 0
        or output_copy_ns <= 0
        or mem_register_ns <= 0
        or total_ns <= 0
        or execute_ns + input_copy_ns + transform_copy_ns + output_copy_ns
        > total_ns
    ):
        raise ValueError("Phase-4 attention host timing is incomplete or inconsistent")
    return {
        "execute_ns": execute_ns,
        "input_copy_ns": input_copy_ns,
        "transform_copy_ns": transform_copy_ns,
        "output_copy_ns": output_copy_ns,
        "mem_register_ns": mem_register_ns,
        "total_ns": total_ns,
    }


def _validate_profile_provenance(
    args: argparse.Namespace, manifest: dict[str, object], metrics: dict[str, object]
) -> dict[str, object]:
    provenance = _require_mapping(metrics.get("provenance"), "metrics.provenance")
    runner_log = _require_mapping(
        provenance.get("runner_log"), "metrics.provenance.runner_log"
    )
    if (
        runner_log.get("path") != args.log.name
        or runner_log.get("bytes") != args.log.stat().st_size
        or runner_log.get("sha256") != sha256(args.log)
    ):
        raise ValueError("raw profile log does not match the metrics provenance")
    if (
        provenance.get("manifest_file_sha256") != sha256(args.manifest)
        or provenance.get("manifest_canonical_sha256")
        != hashlib.sha256(canonical_json(manifest)).hexdigest()
    ):
        raise ValueError("profile manifest does not match the metrics provenance")
    stage = json.loads(args.stage_provenance.read_text())
    if (
        provenance.get("stage_provenance_sha256") != sha256(args.stage_provenance)
        or provenance.get("stage_provenance") != stage
    ):
        raise ValueError("stage provenance does not match the profile metrics")
    stage_files = _require_mapping(stage.get("files"), "stage_provenance.files")
    policy_label = "fp16" if metrics.get("kv_mode") == "fp16" else "tq4"
    required_stage_files = {
        "turboquant_full_model",
        "run_device.sh",
        "kv_attention/attention_build_receipt.json",
        "kv_attention/libOpPkgExample_arm.so",
        "kv_attention/libOpPkgExample_v81skel.so",
        f"kv_attention/libqnn_tqattn_{policy_label}_decode.so",
        f"kv_attention/libqnn_tqattn_{policy_label}_prefill_r16.so",
    }
    missing = sorted(required_stage_files - stage_files.keys())
    if missing:
        raise ValueError(f"profile stage provenance is incomplete: missing={missing}")
    return {
        "raw_log": {
            "path": str(args.log.resolve()),
            "bytes": args.log.stat().st_size,
            "sha256": sha256(args.log),
        },
        "metrics": {
            "path": str(args.metrics.resolve()),
            "bytes": args.metrics.stat().st_size,
            "sha256": sha256(args.metrics),
        },
        "manifest": {
            "path": str(args.manifest.resolve()),
            "sha256": sha256(args.manifest),
        },
        "stage_provenance": {
            "path": str(args.stage_provenance.resolve()),
            "sha256": sha256(args.stage_provenance),
            "files_canonical_sha256": hashlib.sha256(
                canonical_json(stage_files)
            ).hexdigest(),
            "runner_binary_sha256": stage_files["turboquant_full_model"],
            "attention_build_receipt_sha256": stage_files[
                "kv_attention/attention_build_receipt.json"
            ],
        },
    }


def parse_profile(args: argparse.Namespace) -> None:
    log_text = args.log.read_text()
    manifest = json.loads(args.manifest.read_text())
    metrics = json.loads(args.metrics.read_text())
    model = _require_mapping(manifest.get("model"), "manifest.model")
    schedule = _require_mapping(manifest.get("schedule"), "manifest.schedule")
    layers = int(model.get("num_hidden_layers", 0))
    prefill_tokens = int(schedule.get("prefill_tokens", 0))
    decode_steps = int(schedule.get("decode_steps", -1))
    if (
        model.get("id") != "Qwen/Qwen3-1.7B"
        or layers != 28
        or prefill_tokens != 16
        or decode_steps != 2
    ):
        raise ValueError(
            "Phase-4C instrumented profiling is restricted to the 1.7B "
            "M=16 + 2xM=1 short smoke; it is not the 4B acceptance baseline"
        )
    evidence = _validate_profile_provenance(args, manifest, metrics)
    attention_metrics = _require_mapping(
        metrics.get("attention_backend"), "metrics.attention_backend"
    )
    execution = _require_mapping(
        metrics.get("device_execution"), "metrics.device_execution"
    )
    device = _require_mapping(metrics.get("device"), "metrics.device")
    if (
        metrics.get("performance") is not True
        or metrics.get("dump_intermediates") is not False
        or metrics.get("kv_store") != "rpcmem"
        or metrics.get("kv_capacity") != "active"
        or metrics.get("decode_steps_override") not in (None, decode_steps)
        or metrics.get("kv_mode") not in ("fp16", "tq4-lm-wht")
        or attention_metrics.get("backend") != "htp"
        or attention_metrics.get("host_fallback") is not False
        or execution.get("host_fallback") is not False
        or execution.get("kv_commits") != layers * (1 + decode_steps)
        or device.get("soc_model") != "SM8850"
        or not str(device.get("product_model", "")).startswith("SM-S948")
    ):
        raise ValueError(
            "metrics are not a fail-closed S26 HTP-attention short profile run"
        )
    mode_match = _one_profile_marker(log_text, "FULL_MODEL_MODE", _FULL_MODEL_MODE_RE)
    (
        policy,
        token_mode,
        mode_decode_steps,
        dump_intermediates,
        cpu_attention_algorithm,
        attention_shadow_reference,
        attention_shadow_sequences,
        _input_ids,
        output_dir,
        cache_path,
        mode_pid,
    ) = mode_match.groups()
    pid = int(mode_pid)
    if (
        policy != metrics["kv_mode"]
        or int(mode_decode_steps) != decode_steps
        or dump_intermediates != "0"
        or (cpu_attention_algorithm is not None and
            cpu_attention_algorithm not in ("two-pass", "packed-online"))
        or (attention_shadow_reference is not None and
            attention_shadow_reference not in ("two-pass", "packed-online"))
        or (attention_shadow_sequences is not None and
            attention_shadow_sequences != "none")
        or execution.get("pid") != pid
    ):
        raise ValueError("FULL_MODEL_MODE differs from profile metrics or smoke schedule")
    performance = parse_performance_log(
        manifest,
        log_text,
        policy=policy,
        token_mode=token_mode,
        decode_steps=decode_steps,
        output_dir=output_dir,
        cache_path=cache_path,
    )
    if performance.get("attention_backend") != "htp" or performance.get("pid") != pid:
        raise ValueError("Phase-7 performance markers did not measure HTP attention")
    expected_calls = layers * (1 + decode_steps)
    # The production adapter owns one graph context for each emitted row
    # shape (M=16 prefill and M=1 decode).  Every context persistently
    # registers every per-layer CURRENT_PACKED plane slice plus its fixed
    # query/output/scalar/transform buffers.  Checking the exact count keeps a
    # historical whole-plane adapter receipt from being accepted as evidence
    # for the current per-layer-slice contract.
    row_contexts = 1 + int(decode_steps > 0 and prefill_tokens != 1)
    if policy == "fp16":
        registrations_per_context = layers * 2 + 6
    else:
        registrations_per_context = layers * 4 + 12
    expected_persistent_registrations = (
        row_contexts * registrations_per_context
    )
    attention_summary = _parse_attention_summary(
        log_text,
        expected_calls=expected_calls,
        expected_pid=pid,
        expected_persistent_registrations=expected_persistent_registrations,
    )
    if any(
        attention_metrics.get(key) != value
        for key, value in attention_summary.items()
    ):
        raise ValueError("attention summary differs from the bound metrics receipt")
    attention_timing = _parse_attention_timing(log_text, expected_pid=pid)

    profile_match = _one_profile_marker(
        log_text, "PHASE4_ATTENTION_DSP_PROFILE", _PROFILE_RE
    )
    values = [int(value) for value in profile_match.groups()]
    collect, schema, frequency, *profile_tail = values
    ticks, profile_pid = profile_tail[:-1], profile_tail[-1]
    if (
        collect != 1
        or schema != 1
        or frequency != _PROFILE_QTIMER_HZ
        or profile_pid != pid
        or ticks[-1] <= 0
        or ticks[-1] < sum(ticks[:-1])
    ):
        raise ValueError("DSP profile was not collected by the instrumented graph")
    stages = _profile_stage_values(ticks, frequency)
    sequence_buckets = []
    bucket_lines = [
        line
        for line in log_text.splitlines()
        if line.startswith("PHASE4_ATTENTION_SEQUENCE_BUCKET ")
    ]
    seen_lengths: set[int] = set()
    for line in bucket_lines:
        match = _SEQUENCE_BUCKET_RE.fullmatch(line)
        if match is None:
            raise ValueError("malformed Phase-4 sequence-length profile bucket")
        values = [int(value) for value in match.groups()]
        (
            sequence_length,
            calls,
            execute_ns,
            total_ns,
            bucket_schema,
            bucket_hz,
            *bucket_tail,
        ) = values
        bucket_ticks, bucket_pid = bucket_tail[:-1], bucket_tail[-1]
        if (
            sequence_length <= 0
            or sequence_length in seen_lengths
            or calls <= 0
            or execute_ns <= 0
            or total_ns < execute_ns
            or bucket_pid != pid
        ):
            raise ValueError("invalid Phase-4 sequence-length profile bucket")
        if bucket_schema != 1 or bucket_hz != _PROFILE_QTIMER_HZ:
            raise ValueError("every sequence bucket must use schema 1 at 19.2 MHz")
        if bucket_ticks[-1] <= 0 or bucket_ticks[-1] < sum(bucket_ticks[:-1]):
            raise ValueError("sequence bucket DSP timing is incomplete")
        seen_lengths.add(sequence_length)
        sequence_buckets.append(
            {
                "sequence_length": sequence_length,
                "calls": calls,
                "dispatch_execute_ns": execute_ns,
                "adapter_total_ns": total_ns,
                "mean_dispatch_execute_ns": execute_ns / calls,
                "mean_adapter_total_ns": total_ns / calls,
                "stages": _profile_stage_values(bucket_ticks, bucket_hz),
            }
        )
    if not sequence_buckets:
        raise ValueError("no Phase-4 sequence-length profile buckets found")
    sequence_buckets.sort(key=lambda item: int(item["sequence_length"]))
    expected_lengths = list(
        range(prefill_tokens, prefill_tokens + decode_steps + 1)
    )
    if [item["sequence_length"] for item in sequence_buckets] != expected_lengths:
        raise ValueError("sequence buckets do not cover the fixed smoke schedule")
    if any(item["calls"] != layers for item in sequence_buckets):
        raise ValueError("each smoke sequence bucket must cover every decoder layer")
    if sum(int(item["calls"]) for item in sequence_buckets) != expected_calls:
        raise ValueError("sequence bucket call count differs from graph dispatch count")
    if (
        sum(int(item["dispatch_execute_ns"]) for item in sequence_buckets)
        != attention_timing["execute_ns"]
        or sum(int(item["adapter_total_ns"]) for item in sequence_buckets)
        != attention_timing["total_ns"]
    ):
        raise ValueError("sequence bucket host timing does not reconcile to aggregate timing")
    for name in _PROFILE_STAGE_NAMES:
        if sum(int(item["stages"][name]["ticks"]) for item in sequence_buckets) != int(
            stages[name]["ticks"]
        ):
            raise ValueError(f"sequence bucket {name} ticks do not reconcile")

    latency = _require_mapping(performance.get("latency"), "performance.latency")
    transfer = _require_mapping(performance.get("transfer"), "performance.transfer")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scope": "qwen3_1_7b_phase4c_short_smoke_instrumented",
                "model_role": "1.7B fast smoke only; 4B remains the final acceptance baseline",
                "qtimer_hz": frequency,
                "warning": (
                    "instrumented short diagnostic pass; TPOT/token-s use the "
                    "canonical Phase-7 field definitions but are not canonical "
                    "4B acceptance or production-performance baselines"
                ),
                "policy": policy,
                "device": device,
                "end_to_end_latency": {
                    "ttft_ns": latency["ttft_ns"],
                    "decode_total_ns": latency["decode_total_ns"],
                    "decode_tokens": decode_steps,
                    "tpot_ns": latency["tpot_ns"],
                    "token_per_second": latency["token_per_second"],
                    "source": "validated PHASE7_RUN",
                    "instrumented": True,
                },
                "dispatch": {
                    "kind": attention_summary["dispatch"],
                    "attention_calls": attention_summary["htp_attention_calls"],
                    "graph_executes": attention_summary["adapter_graph_executes"],
                    "mean_graph_executes_per_attention_call": (
                        attention_summary["adapter_graph_executes"]
                        / attention_summary["htp_attention_calls"]
                    ),
                },
                "memory_registration": {
                    "persistent_registrations": attention_summary[
                        "adapter_persistent_mem_registrations"
                    ],
                    "plane_reregistrations": attention_summary[
                        "adapter_plane_reregistrations"
                    ],
                    "registration_ns": attention_timing["mem_register_ns"],
                },
                "client_transfers": {
                    "cpu_to_htp_copies": attention_summary["adapter_input_copies"],
                    "cpu_to_htp_bytes": attention_summary[
                        "adapter_input_copy_bytes"
                    ],
                    "htp_to_cpu_copies": attention_summary[
                        "adapter_output_copies"
                    ],
                    "htp_to_cpu_bytes": attention_summary[
                        "adapter_output_copy_bytes"
                    ],
                    "kv_output_or_full_cache_staging_copies": attention_summary[
                        "kv_output_staging_copies"
                    ],
                    "dense_kv_materialization_bytes": attention_summary[
                        "dense_kv_materialization_bytes"
                    ],
                    "linear_graph_client_transfer": transfer,
                },
                "adapter_host_timing": attention_timing,
                "stages": stages,
                "sequence_buckets": sequence_buckets,
                "counters": attention_summary,
                "evidence": evidence,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def quality_report(args: argparse.Namespace) -> None:
    if args.fp16_ppl <= 0.0 or args.tq4_ppl <= 0.0:
        raise ValueError("PPL values must be positive")
    relative = args.tq4_ppl / args.fp16_ppl - 1.0
    passed = (
        None
        if args.max_relative_increase is None
        else relative <= args.max_relative_increase
    )
    report = {
        "schema_version": 1,
        "comparison": "htp_fp16_vs_htp_tq4_quantization_quality",
        "fp16_ppl": args.fp16_ppl,
        "tq4_ppl": args.tq4_ppl,
        "absolute_increase": args.tq4_ppl - args.fp16_ppl,
        "relative_increase": relative,
        "max_relative_increase": args.max_relative_increase,
        "passed": passed,
        "note": (
            "quality diagnostic; implementation correctness is the separate "
            "same-policy CPU/HTP gate. No pass/fail is assigned unless an "
            "experiment-specific threshold is supplied."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if passed is False:
        raise SystemExit("Phase-4 TQ4 quantization-quality retention gate failed")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-adapter")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--sdk-root", default=os.environ.get("QNN_SDK_ROOT", "/home/hjw/qairt/2.48.0.260626"))
    build.add_argument("--hexagon-root", default=os.environ.get("HEXAGON_SDK_ROOT", "/home/hjw/Hexagon_SDK/6.6.0.0"))
    build.add_argument("--hexagon-tools-version", default="19.0.07")
    build.add_argument("--ndk-root", default=os.environ.get("ANDROID_NDK_ROOT", "/home/hjw/android-ndk-r26c"))
    build.add_argument("--profile", action="store_true")
    build.add_argument("--kernel-diagnostic", action="store_true",
                       help="diagnostic-only per-slice qtimer logging; preserves integrated graph signatures")
    build.add_argument("--prefill-kernel-mode", choices=("scalar", "reuse"), default="scalar",
                       help="exact FP16 SiLU memoization and per-row RoPE reuse; M=1 unchanged")
    build.add_argument("--prefill-fast", action="store_true",
                       help="opt-in exact prefill memo and residual-pass optimization; requires reuse")
    build.add_argument("--attention-reconstruction-mode", choices=("scalar", "hvx"), default="scalar",
                       help="opt-in strict-IEEE HVX TQ4 reconstruction; requires independent numeric validation")
    build.add_argument("--attention-row-block", type=int, choices=(1, 4, 8, 16), default=4,
                       help="bounded attention query-row reuse; M=1 order unchanged, numeric/stack validation required")
    build.add_argument("--package-only", action="store_true",
                       help="build only a runtime op-package overlay; do not rebuild model libraries or contexts")
    build.add_argument("--build-x86", action="store_true",
                       help="also build the host op package for offline decoder-layer contexts")
    build.add_argument(
        "--decoder-attention-memory", choices=("ddr", "auto"), default="ddr",
        help="decoder-layer Chunk op placement: DDR (default) or original automatic DDR/TCM; requires rebuilding its contexts",
    )
    build.add_argument(
        "--kv-capacity",
        choices=("active", "plan"),
        default="active",
        help="compile plane tensors for the active schedule (recommended) or historical plan maximum",
    )
    build.add_argument("--force", action="store_true")
    build.set_defaults(func=build_adapter)
    compare = sub.add_parser("compare")
    compare.add_argument("--reference-dir", type=Path, required=True)
    compare.add_argument("--candidate-dir", type=Path, required=True)
    compare.add_argument("--reference-metrics", type=Path, required=True)
    compare.add_argument("--candidate-metrics", type=Path, required=True)
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument(
        "--gate-profile",
        choices=("smoke", "chunk-ppl", "chunk-canary"),
        required=True,
    )
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--reference-cache", type=Path)
    compare.add_argument("--candidate-cache", type=Path)
    # Freeze one same-policy end-to-end gate for FP16 and TQ4 before looking at
    # the TQ4 candidate.  The stricter op-local foundation gate remains
    # rel-RMS<=2e-4/cosine>=0.999999; this full-decoder gate allows the small
    # online-softmax ordering difference to propagate through later layers.
    compare.add_argument("--max-relative-rms", type=float, default=0.03)
    compare.add_argument("--min-cosine", type=float, default=0.9995)
    compare.add_argument(
        "--max-normalized-absolute-error", type=float, default=0.04
    )
    compare.add_argument("--min-argmax-rate", type=float, default=0.99)
    compare.add_argument("--max-absolute-error", type=float, default=None)
    compare.add_argument("--require-cache-byte-exact", action="store_true")
    compare.add_argument(
        "--reference-attention-algorithm",
        choices=("two-pass", "packed-online"),
        default=None,
        help="require the CPU metrics to prove this numerical recurrence",
    )
    compare.add_argument(
        "--require-shadow-reference",
        choices=("two-pass", "packed-online"),
        default=None,
        help="require the HTP same-invocation shadow to use this CPU oracle",
    )
    compare.add_argument(
        "--require-shadow-sequences",
        type=positive_sorted_csv,
        default=None,
        metavar="128,256,...",
        help="require every layer to carry shadow evidence at these sequence lengths",
    )
    compare.add_argument(
        "--diagnostic-only",
        action="store_true",
        help=(
            "record end-to-end propagation without making it the implementation "
            "gate; same-invocation CPU-shadow evidence remains mandatory"
        ),
    )
    compare.set_defaults(func=compare_outputs)
    profile = sub.add_parser("parse-profile")
    profile.add_argument("--log", type=Path, required=True)
    profile.add_argument("--metrics", type=Path, required=True)
    profile.add_argument("--manifest", type=Path, required=True)
    profile.add_argument("--stage-provenance", type=Path, required=True)
    profile.add_argument("--output", type=Path, required=True)
    profile.set_defaults(func=parse_profile)
    quality = sub.add_parser("quality")
    quality.add_argument("--fp16-ppl", type=float, required=True)
    quality.add_argument("--tq4-ppl", type=float, required=True)
    quality.add_argument(
        "--max-relative-increase",
        type=float,
        default=None,
        help="optional experiment-specific gate; omitted records a diagnostic only",
    )
    quality.add_argument("--output", type=Path, required=True)
    quality.set_defaults(func=quality_report)
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    arguments.func(arguments)
