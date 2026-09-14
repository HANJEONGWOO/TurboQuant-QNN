"""Explicit decoder Chunk placement selection and source-bound build evidence."""

from argparse import Namespace
import hashlib
import json
from pathlib import Path

import pytest

from scripts.runtime import htp_adapter as builder


def test_decoder_attention_memory_cli_default_and_choices() -> None:
    arguments = ["build-adapter", "--plan", "plan", "--output-dir", "output"]
    assert builder.parser().parse_args(arguments).decoder_attention_memory == "ddr"
    for memory in ("ddr", "auto"):
        assert builder.parser().parse_args(
            [*arguments, "--decoder-attention-memory", memory]
        ).decoder_attention_memory == memory
    with pytest.raises(SystemExit):
        builder.parser().parse_args([*arguments, "--decoder-attention-memory", "tcm"])


@pytest.mark.parametrize("memory", ["ddr", "auto"])
def test_package_hashes_actual_injected_memory_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory: str,
) -> None:
    sdk = tmp_path / "sdk"
    stock = sdk / "examples/QNN/OpPackage/HTP"
    (stock / "QHPI").mkdir(parents=True)
    (stock / "QHPI/ExampleOpPackageInterface.cpp").write_text("// test SDK interface\n")
    (stock / "Makefile").write_text("# mock makefile\n")
    monkeypatch.setattr(builder, "patch_interface", lambda *args, **kwargs: None)
    monkeypatch.setattr(builder, "patch_v81_strict_qfloat_flags", lambda *args: None)
    targets = []

    def mock_make(command: list[str], *, cwd: Path, env: dict) -> None:
        # No compiler/SDK executable is run by this provenance test.
        target = command[1]
        targets.append(target)
        libraries = {"htp_v81": "hexagon-v81", "htp_aarch64": "aarch64-android",
                     "htp_x86": "x86_64-linux-clang"}
        path = (cwd / "build" / libraries[target] / "libQnnHtpOpPackageExample.so"
                if target in libraries else cwd / target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(target.encode())

    monkeypatch.setattr(builder, "run", mock_make)
    args = Namespace(sdk_root=sdk, hexagon_root=tmp_path / "hexagon",
                     hexagon_tools_version="unused", ndk_root=tmp_path / "ndk",
                     profile=False, build_x86=True, decoder_attention_memory=memory)
    output = tmp_path / "package"
    builder.build_package(args, output)
    receipt = json.loads((output / "op_package_build_receipt.json").read_text())
    source = output / "oppkg_build" / builder.STATE_EA_ATTENTION_OP.name
    define = (f"#define TQ_EA_DDR_ONLY {int(memory == 'ddr')}\n"
              "#define TQ_KERNEL_DIAGNOSTIC 0\n")
    assert source.read_text() == define + builder.STATE_EA_ATTENTION_OP.read_text()
    assert receipt["source_sha256"][source.name] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert receipt["decoder_attention_memory"] == memory
    assert receipt["compile_definitions"]["TQ_EA_DDR_ONLY"] == int(memory == "ddr")
    assert receipt["compile_definitions"]["TQ_USE_TENSOR_PROPERTIES"] == 1
    append_source = output / "oppkg_build" / builder.ALLHEAD_APPEND_OP.name
    assert append_source.read_text() == (
        "#define TQ_USE_TENSOR_PROPERTIES 1\n" + builder.ALLHEAD_APPEND_OP.read_text()
    )
    assert receipt["source_sha256"][append_source.name] == hashlib.sha256(
        append_source.read_bytes()
    ).hexdigest()
    assert set(receipt["artifact_sha256"]) == {
        "libOpPkgExample_arm.so", "libOpPkgExample_v81skel.so", "libOpPkgExample_x86.so",
    }
    assert targets[:3] == ["htp_v81", "htp_aarch64", "htp_x86"]
    assert not receipt["profile_instrumented"]


@pytest.mark.parametrize("memory", ["", "tcm", None, True])
def test_invalid_memory_rejected_before_any_build_output_change(tmp_path: Path, memory) -> None:
    output = tmp_path / "package"
    output.mkdir()
    sentinel = output / "user-data"
    sentinel.write_text("keep")
    args = Namespace(decoder_attention_memory=memory, force=True, output_dir=output)
    for function in (lambda: builder.build_package(args, output),
                     lambda: builder.build_adapter(args)):
        with pytest.raises(ValueError, match="ddr or auto"):
            function()
        assert sentinel.read_text() == "keep"


def test_chunk_properties_use_wide_range_and_explicit_prepare_guard() -> None:
    source = builder.STATE_EA_ATTENTION_OP.read_text()
    assert "#define TQ_EA_DDR_ONLY 0" in source
    assert "#if TQ_EA_DDR_ONLY != 0 && TQ_EA_DDR_ONLY != 1" in source
    assert "#if TQ_EA_DDR_ONLY && !defined(PREPARE_DISABLED)" in source
    assert "!defined(__aarch64__)" not in source
    assert "__has_include" not in source
    assert "properties.num_outputs = 33;" in source
    assert "properties.is_flat.set_at_and_above(0);" in source
    assert "properties.is_main_memory.set_at_and_above(0);" in source
    assert source.index("qhpi_register_ops_v1(1, &chunk_op") < source.index(
        "hnnx::register_tensor_properties"
    )
    assert "#define TQ_EA_RUNTIME_DIAGNOSTIC" not in source


@pytest.mark.parametrize("memory", ["ddr", "auto"])
def test_attention_receipt_explicitly_records_memory_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory: str,
) -> None:
    plan = tmp_path / "full_model.plan"
    plan.write_text("# mocked geometry\n")
    geometry = {
        "model.num_layers": "36", "model.num_query_heads": "32",
        "model.num_kv_heads": "8", "model.head_dim": "128",
        "model.hidden_size": "2560", "model.intermediate_size": "9728",
        "model.vocab_size": "151936", "cache.max_tokens": "1024",
        "model.prefill_tokens": "128", "model.decode_steps": "0",
    }
    monkeypatch.setattr(builder, "read_plan", lambda path: geometry)

    def mock_package(args, output: Path) -> None:
        (output / "tq_decode_attention_scalar_oracle_v81.o").write_bytes(b"oracle")
        (output / "libOpPkgExample_arm.so").write_bytes(b"arm")
        (output / "libOpPkgExample_v81skel.so").write_bytes(b"v81")

    monkeypatch.setattr(builder, "build_package", mock_package)
    monkeypatch.setattr(builder, "build_models", lambda *args: None)
    output = tmp_path / "adapter"
    args = Namespace(plan=plan, output_dir=output, force=False, profile=False,
                     kv_capacity="plan", decoder_attention_memory=memory)
    builder.build_adapter(args)
    attention_path = output / "attention_build_receipt.json"
    attention = json.loads(attention_path.read_text())
    decoder = json.loads((output / "decoder_build_receipt.json").read_text())
    assert attention["contract"]["decoder_attention_memory"] == memory
    assert attention["contract"]["tq4_layer_append_tensor_properties"] == "flat_ddr"
    assert decoder["phase4_parent_receipt_sha256"] == hashlib.sha256(
        attention_path.read_bytes()
    ).hexdigest()
