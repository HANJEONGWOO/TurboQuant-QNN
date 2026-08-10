"""Host-side numerical emulation of the Phase-5 QNN W16A16 linears.

The emulator intentionally models only the graph-boundary contract that is
present in immutable Phase-5 artifacts:

* BF16 source weights are quantized per output row to signed W16.
* every input row is normalized by its absolute maximum and transported through
  the graph's asymmetric unsigned-A16 encoding;
* the dequantized input and weight use a float32 matrix multiplication; and
* the graph-specific unsigned-A16 output encoding is applied before restoring
  the row absolute maximum.

QAIRT/HTP accumulator partitioning and requantization internals are not public,
so this module is a QNN-metadata-matched numerical emulator, not a bit-exact HTP
simulator.
"""

from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .device_kv import QNN_DATATYPE_UFIXED_POINT_16
from .correctness import (
    PHASE6_DECODE_STEPS,
    PHASE6_DEVICE_INDEX_SCHEMA,
    PHASE6_MODES,
    PHASE6_POLICIES,
    argmax_agreement_metrics,
    case_key,
    expected_checkpoint_keys,
    load_descriptor_array,
    per_row_metrics,
    phase6_steps,
    token_agreement_metrics,
    validate_correctness_manifest,
    verify_descriptor,
)
from .full_model import (
    DEFAULT_PREFILL_TOKENS,
    LINEAR_NAMES,
    QNN_DATATYPE_SFIXED_POINT_16,
    WEIGHT_PROFILE_ALL_W16A16,
    activation_transport_contract,
    canonical_json,
    checked_sha256,
    sha256_bytes,
    sha256_file,
    validate_full_model_manifest,
    weight_quantization_contract,
)


HOST_W16A16_SCHEMA = 1
HOST_W16A16_METRICS_SCHEMA = 1
HOST_W16A16_SCOPE = "qwen3_1_7b_host_w16a16_graph_boundary_emulation"
HOST_W16A16_METRICS_SCOPE = "qwen3_1_7b_host_w16a16_diagnostic_comparison"

A16_QMIN = 0
A16_QMAX = 65_535
W16_QMIN = -32_768
W16_QMAX = 32_639
GRAPH_SHAPES = ("prefill", "decode")


def emulation_contract() -> dict[str, object]:
    """Return the explicit boundary between reproduced and unknown behavior."""

    return {
        "name": "qnn_metadata_matched_w16a16_graph_boundary_v1",
        "diagnostic_only": True,
        "htp_bit_exact": False,
        "source_weight_dtype": "BFLOAT16",
        "execution_dtype": "FLOAT32",
        "weight": {
            "bits": 16,
            "axis": 0,
            "schema": "symmetric",
            "scale": "float32(row_absmax/32639)",
            "offset": 0,
            "qmin": W16_QMIN,
            "qmax": W16_QMAX,
            "rounding": "nearest_half_away_from_zero",
        },
        "activation": {
            "bits": 16,
            "schema": "asymmetric",
            "transport": activation_transport_contract(),
            "qmin": A16_QMIN,
            "qmax": A16_QMAX,
            "input_rounding": "nearest_half_up_after_unsigned_clamp",
            "emulated_output_rounding": "nearest_half_up_after_unsigned_clamp",
            "htp_output_rounding_known": False,
            "encode": "q=round(clamp((x/row_absmax)/scale-offset,0,65535))",
            "decode": "x=(q+offset)*scale*row_absmax",
            "zero_row_restore": 1.0,
        },
        "linear_accumulator": "FLOAT32_DEQUANTIZED_MATMUL",
        "unknown_htp_internals": [
            "accumulator_width_and_partition",
            "fixed_point_requant_multiplier",
            "internal_output_rounding",
            "fused_schedule_transformations",
        ],
        "emulated_ops": [*LINEAR_NAMES, "lm_head"],
        "nonlinear_execution": "PYTORCH_FLOAT32_FROM_BFLOAT16_CHECKPOINT",
        "kv_execution": "EXISTING_HOST_TURBOQUANT_REFERENCE_PATH",
    }


def _require_finite(values: torch.Tensor, *, label: str) -> None:
    if not torch.isfinite(values).all():
        raise ValueError(f"{label} contains NaN or Inf")


def round_half_away_from_zero(values: torch.Tensor) -> torch.Tensor:
    """Mirror C/C++ ``round`` rather than PyTorch's ties-to-even rounding."""

    _require_finite(values, label="rounding input")
    return torch.where(values >= 0, torch.floor(values + 0.5), torch.ceil(values - 0.5))


@dataclass(frozen=True)
class AffineEncoding:
    scale: float
    offset: int
    dimensions: tuple[int, int]

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.scale)) or float(self.scale) <= 0:
            raise ValueError("affine scale must be finite and positive")
        if len(self.dimensions) != 2 or any(int(value) <= 0 for value in self.dimensions):
            raise ValueError("affine dimensions must contain two positive values")
        if not -(2**31) <= int(self.offset) < 2**31:
            raise ValueError("affine offset is outside int32")


@dataclass(frozen=True)
class LinearGraphEncoding:
    key: str
    shape: str
    input: AffineEncoding
    output: AffineEncoding

    def __post_init__(self) -> None:
        if self.shape not in GRAPH_SHAPES:
            raise ValueError(f"unsupported graph shape: {self.shape}")


@dataclass(frozen=True)
class LinearSpec:
    weight_key: str
    module_path: str
    op: str
    weight_descriptor: Mapping[str, object]
    scale_sha256: str
    graphs: Mapping[str, LinearGraphEncoding]


@dataclass
class SaturationStats:
    calls: int = 0
    rows: int = 0
    input_low: int = 0
    input_high: int = 0
    output_low: int = 0
    output_high: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "rows": self.rows,
            "input_low": self.input_low,
            "input_high": self.input_high,
            "output_low": self.output_low,
            "output_high": self.output_high,
        }


def a16_quantize_dequantize(
    values: torch.Tensor, encoding: AffineEncoding
) -> tuple[torch.Tensor, int, int]:
    """Apply one unsigned-A16 graph encoding and return saturation counts."""

    values = values.to(dtype=torch.float32)
    _require_finite(values, label="A16 input")
    transformed = values / float(encoding.scale) - int(encoding.offset)
    low = int(torch.count_nonzero(transformed < A16_QMIN).item())
    high = int(torch.count_nonzero(transformed > A16_QMAX).item())
    # The clamped domain is non-negative, so floor(x + 0.5) exactly matches
    # std::round for the C++ transport, including half-way values.
    quantized = torch.floor(
        transformed.clamp(min=A16_QMIN, max=A16_QMAX) + 0.5
    )
    restored = (quantized + int(encoding.offset)) * float(encoding.scale)
    _require_finite(restored, label="A16 dequantized output")
    return restored, low, high


def w16_row_scales(weight: torch.Tensor) -> torch.Tensor:
    """Reproduce QAIRT's retained per-row scale values in float32."""

    if weight.ndim != 2 or weight.numel() == 0:
        raise ValueError("W16 weight must be a non-empty matrix")
    values = weight.to(dtype=torch.float32)
    _require_finite(values, label="W16 source weight")
    absolute = torch.amax(torch.abs(values), dim=1)
    # QAIRT's all-zero-row fallback is not represented by the pinned model.  A
    # scale of one keeps a synthetic zero row exactly zero and avoids division
    # by zero in deterministic unit tests.
    return torch.where(
        absolute > 0,
        absolute / torch.tensor(float(W16_QMAX), dtype=torch.float32),
        torch.ones_like(absolute),
    )


def w16_quantize_dequantize(
    weight: torch.Tensor, scales: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ideal per-row signed-W16 Q/DQ to a float32 matrix."""

    values = weight.to(dtype=torch.float32)
    if scales is None:
        scales = w16_row_scales(values)
    scales = scales.to(dtype=torch.float32)
    if scales.ndim != 1 or scales.shape[0] != values.shape[0]:
        raise ValueError("W16 scale count differs from output rows")
    if not torch.isfinite(scales).all() or torch.any(scales <= 0):
        raise ValueError("W16 scales must be finite and positive")
    transformed = values / scales[:, None]
    quantized = round_half_away_from_zero(transformed).clamp(
        min=W16_QMIN, max=W16_QMAX
    )
    restored = quantized * scales[:, None]
    _require_finite(restored, label="W16 dequantized weight")
    return restored, scales


def weight_scale_sha256(scales: torch.Tensor | np.ndarray) -> str:
    """Hash scales using the little-endian float64 representation in QAIRT JSON."""

    if isinstance(scales, torch.Tensor):
        values = scales.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        values = np.asarray(scales, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("weight scale hash requires a finite non-empty vector")
    payload = values.astype("<f8", copy=False).tobytes()
    return hashlib.sha256(payload).hexdigest()


def _safe_payload(root: Path, descriptor: Mapping[str, object], *, label: str) -> Path:
    relative = PurePosixPath(str(descriptor.get("path", "")))
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or "." in relative.parts
    ):
        raise ValueError(f"{label} path is not a safe artifact-relative path")
    unresolved = root / Path(*relative.parts)
    if unresolved.is_symlink() or not unresolved.is_file():
        raise FileNotFoundError(f"{label} is not a regular file: {unresolved}")
    resolved = unresolved.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes the Phase-5 artifact") from error
    expected_bytes = int(descriptor.get("bytes", -1))
    if resolved.stat().st_size != expected_bytes:
        raise ValueError(f"{label} byte count differs from its descriptor")
    expected_sha = checked_sha256(descriptor.get("sha256"), field=f"{label}.sha256")
    if sha256_file(resolved) != expected_sha:
        raise RuntimeError(f"{label} SHA-256 differs from its descriptor")
    return resolved


def _affine(graph: Mapping[str, object], name: str) -> AffineEncoding:
    qnn = graph.get("qnn")
    if not isinstance(qnn, Mapping) or not isinstance(qnn.get(name), Mapping):
        raise ValueError(f"graph {graph.get('key')} has no QNN {name} encoding")
    value = qnn[name]
    if int(value.get("dtype", -1)) != QNN_DATATYPE_UFIXED_POINT_16:
        raise ValueError(f"graph {graph.get('key')} {name} is not unsigned A16")
    dimensions = tuple(int(item) for item in value.get("dimensions", ()))
    return AffineEncoding(
        scale=float(value.get("scale", math.nan)),
        offset=int(value.get("offset", 2**31)),
        dimensions=dimensions,  # type: ignore[arg-type]
    )


def _module_path(weight_key: str, op: str) -> str:
    if weight_key == "lm_head":
        return "lm_head"
    _, layer_text, _ = weight_key.split("/")
    branch = "self_attn" if op in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
    return f"model.layers.{int(layer_text)}.{branch}.{op}"


def build_linear_specs(
    phase5_manifest: Mapping[str, object],
    phase5_root: str | Path,
    *,
    graph_shapes: tuple[str, ...] = GRAPH_SHAPES,
    prefill_rows: int = DEFAULT_PREFILL_TOKENS,
) -> tuple[LinearSpec, ...]:
    """Validate and resolve every unique W16 linear from a Phase-5 artifact."""

    if (
        not graph_shapes
        or len(set(graph_shapes)) != len(graph_shapes)
        or any(shape not in GRAPH_SHAPES for shape in graph_shapes)
    ):
        raise ValueError("graph_shapes must be a non-empty unique subset of known shapes")
    if prefill_rows <= 0:
        raise ValueError("prefill_rows must be positive")
    validate_full_model_manifest(phase5_manifest)
    expected_quantization = weight_quantization_contract(WEIGHT_PROFILE_ALL_W16A16)
    if phase5_manifest.get("weight_quantization") != expected_quantization:
        raise ValueError("host W16A16 emulation requires the all-W16A16 Phase-5 profile")
    root = Path(phase5_root).resolve()
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(f"Phase-5 artifact root is not a regular directory: {root}")
    weights = phase5_manifest["weights"]
    graphs = phase5_manifest["graphs"]
    model = phase5_manifest.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("Phase-5 model contract is missing")
    num_layers = int(model.get("num_hidden_layers", 0))
    expected_weight_count = num_layers * len(LINEAR_NAMES) + 1
    if len(weights) != expected_weight_count:
        raise ValueError("Phase-5 W16 weight coverage differs")

    by_weight: dict[str, dict[str, Mapping[str, object]]] = {}
    for graph_key, graph in graphs.items():
        if not isinstance(graph, Mapping):
            raise ValueError(f"graph {graph_key} is invalid")
        weight_key = str(graph.get("weight_key", ""))
        shape = str(graph.get("shape", ""))
        if shape not in GRAPH_SHAPES:
            raise ValueError(f"graph {graph_key} has an invalid shape")
        if graph.get("key") != graph_key or graph.get("quantization") != expected_quantization[
            "ops"
        ][str(graph.get("op", ""))]:
            raise ValueError(f"graph {graph_key} W16A16 contract differs")
        by_weight.setdefault(weight_key, {})[shape] = graph
    if set(by_weight) != set(weights):
        raise ValueError("graph and weight coverage differ")

    specs = []
    for weight_key in sorted(weights):
        descriptor = weights[weight_key]
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"weight {weight_key} descriptor is invalid")
        payload = _safe_payload(root, descriptor, label=f"weight {weight_key}")
        pair = by_weight[weight_key]
        if not set(graph_shapes).issubset(pair):
            raise ValueError(
                f"weight {weight_key} lacks requested graph coverage: {graph_shapes}"
            )
        op = str(descriptor.get("op", ""))
        scale_hashes: set[str] = set()
        resolved_graphs: dict[str, LinearGraphEncoding] = {}
        for shape in graph_shapes:
            graph = pair[shape]
            qnn = graph.get("qnn")
            qweight = qnn.get("weight") if isinstance(qnn, Mapping) else None
            expected_shape = [int(value) for value in descriptor["shape"]]
            if (
                not isinstance(qweight, Mapping)
                or int(qweight.get("dtype", -1)) != QNN_DATATYPE_SFIXED_POINT_16
                or int(qweight.get("bitwidth", -1)) != 16
                or int(qweight.get("axis", -1)) != 0
                or int(qweight.get("offset", 1)) != 0
                or qweight.get("symmetric") is not True
                or qweight.get("dimensions") != expected_shape
                or int(qweight.get("scale_count", -1)) != expected_shape[0]
            ):
                raise ValueError(f"graph {graph['key']} W16 tensor metadata differs")
            scale_hashes.add(
                checked_sha256(
                    qweight.get("scale_sha256"),
                    field=f"graphs[{graph['key']}].qnn.weight.scale_sha256",
                )
            )
            input_encoding = _affine(graph, "input")
            output_encoding = _affine(graph, "output")
            expected_rows = prefill_rows if shape == "prefill" else 1
            if (
                input_encoding.dimensions != (expected_rows, expected_shape[1])
                or output_encoding.dimensions != (expected_rows, expected_shape[0])
            ):
                raise ValueError(f"graph {graph['key']} A16 dimensions differ")
            resolved_graphs[shape] = LinearGraphEncoding(
                key=str(graph["key"]),
                shape=shape,
                input=input_encoding,
                output=output_encoding,
            )
        if len(scale_hashes) != 1:
            raise ValueError(f"weight {weight_key} prefill/decode scales differ")
        # Retain the resolved path in an internal copy without weakening the
        # immutable JSON descriptor used in provenance.
        descriptor_copy = dict(descriptor)
        descriptor_copy["_resolved_path"] = str(payload)
        specs.append(
            LinearSpec(
                weight_key=weight_key,
                module_path=_module_path(weight_key, op),
                op=op,
                weight_descriptor=descriptor_copy,
                scale_sha256=next(iter(scale_hashes)),
                graphs=resolved_graphs,
            )
        )
    return tuple(specs)


class W16A16Controller:
    """Own the explicit prefill/decode selection and saturation accounting."""

    def __init__(self) -> None:
        self.active_shape: str | None = None
        self.active_rows: int | None = None
        self._stats: dict[str, SaturationStats] = {}
        self.weight_verification: dict[str, object] = {}

    @contextmanager
    def graph_shape(self, shape: str, *, rows: int | None = None) -> Iterator[None]:
        if shape not in GRAPH_SHAPES:
            raise ValueError(f"unsupported graph shape: {shape}")
        if rows is not None and rows <= 0:
            raise ValueError("graph rows must be positive")
        if self.active_shape is not None:
            raise RuntimeError("W16A16 graph-shape contexts cannot be nested")
        self.active_shape = shape
        self.active_rows = rows
        try:
            yield
        finally:
            self.active_shape = None
            self.active_rows = None

    def reset_stats(self) -> None:
        self._stats.clear()

    def record(
        self,
        graph_key: str,
        *,
        rows: int,
        input_low: int,
        input_high: int,
        output_low: int,
        output_high: int,
    ) -> None:
        value = self._stats.setdefault(graph_key, SaturationStats())
        value.calls += 1
        value.rows += int(rows)
        value.input_low += int(input_low)
        value.input_high += int(input_high)
        value.output_low += int(output_low)
        value.output_high += int(output_high)

    def stats(self) -> dict[str, object]:
        by_graph = {
            key: value.to_dict() for key, value in sorted(self._stats.items())
        }
        totals = SaturationStats()
        for value in self._stats.values():
            totals.calls += value.calls
            totals.rows += value.rows
            totals.input_low += value.input_low
            totals.input_high += value.input_high
            totals.output_low += value.output_low
            totals.output_high += value.output_high
        return {"by_graph": by_graph, "totals": totals.to_dict()}


class W16A16EmulatedLinear(nn.Module):
    """A float32 linear bracketed by the exact retained QNN A16 encodings."""

    def __init__(
        self,
        weight: torch.Tensor,
        spec: LinearSpec,
        controller: W16A16Controller,
    ) -> None:
        super().__init__()
        if weight.dtype != torch.float32 or weight.ndim != 2:
            raise TypeError("emulated linear weight must be a float32 matrix")
        expected = tuple(int(value) for value in spec.weight_descriptor["shape"])
        if tuple(weight.shape) != expected:
            raise ValueError(f"{spec.weight_key} weight shape differs from Phase 5")
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.spec = spec
        self.controller = controller
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        shape = self.controller.active_shape
        if shape is None:
            raise RuntimeError(f"{self.spec.weight_key} ran outside a graph-shape context")
        graph = self.spec.graphs[shape]
        if values.shape[-1] != self.in_features:
            raise ValueError(f"{graph.key} input feature count differs")
        original_shape = tuple(values.shape)
        rows = values.reshape(-1, self.in_features).to(dtype=torch.float32)
        expected_rows = graph.input.dimensions[0]
        active_rows = self.controller.active_rows
        rows_match = (
            rows.shape[0] == expected_rows
            if active_rows is None
            else rows.shape[0] == active_rows and active_rows <= expected_rows
        )
        if (
            not rows_match
            or rows.shape[1] != graph.input.dimensions[1]
            or graph.output.dimensions != (expected_rows, self.out_features)
        ):
            raise ValueError(
                f"{graph.key} input dimensions differ: {tuple(rows.shape)} "
                f"!= {graph.input.dimensions}; active_rows={active_rows}"
            )
        _require_finite(rows, label=f"{graph.key} input")
        absolute = torch.amax(torch.abs(rows), dim=1, keepdim=True)
        restore = torch.where(absolute > 0, absolute, torch.ones_like(absolute))
        normalized = rows / restore
        transported, input_low, input_high = a16_quantize_dequantize(
            normalized, graph.input
        )
        normalized_output = functional.linear(transported, self.weight, bias=None)
        transported_output, output_low, output_high = a16_quantize_dequantize(
            normalized_output, graph.output
        )
        output = transported_output * restore
        _require_finite(output, label=f"{graph.key} output")
        self.controller.record(
            graph.key,
            rows=rows.shape[0],
            input_low=input_low,
            input_high=input_high,
            output_low=output_low,
            output_high=output_high,
        )
        return output.reshape(*original_shape[:-1], self.out_features)


class Float32OutputEmbedding(nn.Module):
    """Keep the immutable BF16 table but expose S26-like float32 activations."""

    def __init__(self, embedding: nn.Embedding) -> None:
        super().__init__()
        if embedding.weight.dtype != torch.bfloat16 or embedding.weight.device.type != "cpu":
            raise TypeError("source embedding must be BF16 on CPU")
        self.embedding = embedding
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.embedding(values).to(dtype=torch.float32)


def _resolve_module(model: nn.Module, path: str) -> tuple[nn.Module, str, nn.Module]:
    parts = path.split(".")
    parent: nn.Module = model
    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]  # type: ignore[index]
        else:
            parent = getattr(parent, part)
        if not isinstance(parent, nn.Module):
            raise TypeError(f"{path} does not resolve through torch modules")
    name = parts[-1]
    child = getattr(parent, name)
    if not isinstance(child, nn.Module):
        raise TypeError(f"{path} is not a torch module")
    return parent, name, child


def _load_quantized_weight(
    spec: LinearSpec,
    target: torch.Tensor,
    *,
    chunk_rows: int,
) -> dict[str, object]:
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    descriptor = spec.weight_descriptor
    shape = tuple(int(value) for value in descriptor["shape"])
    path = Path(str(descriptor["_resolved_path"]))
    raw = np.memmap(path, dtype="<u2", mode="r", shape=shape)
    scales = np.empty(shape[0], dtype=np.float32)
    with torch.no_grad():
        for start in range(0, shape[0], chunk_rows):
            stop = min(start + chunk_rows, shape[0])
            # Copying the chunk gives PyTorch writable, aligned storage and
            # bounds peak memory for the 151936-row tied LM head.
            bits = np.array(raw[start:stop], dtype=np.uint16, copy=True)
            source = torch.from_numpy(bits).view(torch.bfloat16).to(torch.float32)
            restored, chunk_scales = w16_quantize_dequantize(source)
            target[start:stop].copy_(restored)
            scales[start:stop] = chunk_scales.numpy()
    del raw
    actual_scale_sha = weight_scale_sha256(scales)
    if actual_scale_sha != spec.scale_sha256:
        raise RuntimeError(
            f"{spec.weight_key} reconstructed W16 scale SHA differs from QAIRT"
        )
    return {
        "source_path": str(descriptor["path"]),
        "source_bytes": int(descriptor["bytes"]),
        "source_sha256": str(descriptor["sha256"]),
        "shape": list(shape),
        "scale_count": int(scales.size),
        "scale_sha256": actual_scale_sha,
    }


def install_w16a16_emulation(
    model: nn.Module,
    phase5_manifest: Mapping[str, object],
    phase5_root: str | Path,
    *,
    chunk_rows: int = 128,
    graph_shapes: tuple[str, ...] = GRAPH_SHAPES,
    prefill_rows: int = DEFAULT_PREFILL_TOKENS,
) -> W16A16Controller:
    """Replace every Phase-5 linear with its W16A16 graph-boundary emulator."""

    specs = build_linear_specs(
        phase5_manifest,
        phase5_root,
        graph_shapes=graph_shapes,
        prefill_rows=prefill_rows,
    )
    controller = W16A16Controller()
    verification: dict[str, object] = {}
    total_bytes = 0
    embedding_parent, embedding_name, embedding = _resolve_module(
        model, "model.embed_tokens"
    )
    if not isinstance(embedding, nn.Embedding):
        raise TypeError("model.model.embed_tokens must be torch.nn.Embedding")
    setattr(
        embedding_parent,
        embedding_name,
        Float32OutputEmbedding(embedding),
    )
    for spec in specs:
        parent, name, source = _resolve_module(model, spec.module_path)
        if not isinstance(source, nn.Linear) or source.bias is not None:
            raise TypeError(f"{spec.module_path} must be one bias-free torch.nn.Linear")
        expected_shape = tuple(int(value) for value in spec.weight_descriptor["shape"])
        if tuple(source.weight.shape) != expected_shape:
            raise ValueError(f"{spec.module_path} shape differs from Phase 5")
        if source.weight.dtype != torch.bfloat16 or source.weight.device.type != "cpu":
            raise TypeError(
                f"{spec.module_path} must be BF16 on CPU before emulation"
            )
        # Allocate independent float32 W16-Q/DQ storage for every graph.  This
        # both releases the old BF16 linear as installation advances and breaks
        # the tied embedding/LM-head storage without altering the BF16 table.
        target = torch.empty(expected_shape, dtype=torch.float32, device="cpu")
        record = _load_quantized_weight(spec, target, chunk_rows=chunk_rows)
        setattr(parent, name, W16A16EmulatedLinear(target, spec, controller))
        verification[spec.weight_key] = record
        total_bytes += int(record["source_bytes"])
    controller.weight_verification = {
        "unique_weights": len(verification),
        "source_bytes": total_bytes,
        "weights": verification,
    }
    return controller


def _expected_case_keys() -> set[str]:
    return {
        case_key(policy, mode) for policy in PHASE6_POLICIES for mode in PHASE6_MODES
    }


def _validate_case_descriptors(
    case: Mapping[str, object],
    *,
    key: str,
    artifact_root: Path,
) -> None:
    policy, mode = key.split("/")
    if case.get("policy") != policy or case.get("token_mode") != mode:
        raise ValueError(f"host W16A16 case {key} mode binding differs")
    logits = case.get("logits")
    hidden = case.get("layer_hidden")
    if not isinstance(logits, Mapping) or set(logits) != set(phase6_steps()):
        raise ValueError(f"host W16A16 case {key} logits coverage differs")
    if not isinstance(hidden, Mapping) or set(hidden) != set(expected_checkpoint_keys()):
        raise ValueError(f"host W16A16 case {key} checkpoint coverage differs")
    prefix = f"reference_w16a16/{policy}/{mode}/"
    paths: set[str] = set()

    def verify(
        descriptor: Mapping[str, object],
        *,
        label: str,
        dtype: str,
        shape: list[int],
    ) -> None:
        if descriptor.get("dtype") != dtype or descriptor.get("shape") != shape:
            raise ValueError(f"{label} dtype/shape differs")
        path = str(descriptor.get("path", ""))
        if not path.startswith(prefix) or path in paths:
            raise ValueError(f"{label} path is non-canonical or duplicated")
        paths.add(path)
        verify_descriptor(artifact_root, descriptor, label=label)

    for step in phase6_steps():
        rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
        descriptor = logits[step]
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"host W16A16 {key}/{step} logits descriptor is invalid")
        verify(
            descriptor,
            label=f"host W16A16 {key}/{step} logits",
            dtype="IEEE_FLOAT32_LE",
            shape=[rows, int(case["vocab_size"])],
        )
    for checkpoint in expected_checkpoint_keys():
        step = checkpoint.split("/", 1)[0]
        rows = DEFAULT_PREFILL_TOKENS if step == "prefill" else 1
        descriptor = hidden[checkpoint]
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"host W16A16 {key}/{checkpoint} descriptor is invalid")
        verify(
            descriptor,
            label=f"host W16A16 {key}/{checkpoint}",
            dtype="IEEE_FLOAT32_LE",
            shape=[rows, int(case["hidden_size"])],
        )
    predictions = case.get("predicted_tokens")
    if not isinstance(predictions, Mapping):
        raise ValueError(f"host W16A16 {key} predicted-token descriptor is invalid")
    verify(
        predictions,
        label=f"host W16A16 {key} predicted tokens",
        dtype="INT32_LE",
        shape=[PHASE6_DECODE_STEPS + 1],
    )
    if (
        int(case.get("cache_sequence_length", -1))
        != DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS
        or int(case.get("cache_payload_bytes", -1)) <= 0
    ):
        raise ValueError(f"host W16A16 {key} cache accounting differs")


def _validate_saturation(
    saturation: Mapping[str, object],
    phase5_manifest: Mapping[str, object],
    *,
    label: str,
) -> None:
    by_graph = saturation.get("by_graph")
    totals = saturation.get("totals")
    if not isinstance(by_graph, Mapping) or set(by_graph) != set(phase5_manifest["graphs"]):
        raise ValueError(f"{label} graph saturation coverage differs")
    if not isinstance(totals, Mapping):
        raise ValueError(f"{label} total saturation accounting is missing")
    calculated = SaturationStats()
    for key, value in by_graph.items():
        if not isinstance(value, Mapping):
            raise ValueError(f"{label}/{key} saturation entry is invalid")
        shape = str(phase5_manifest["graphs"][key]["shape"])
        expected_calls = 1 if shape == "prefill" else PHASE6_DECODE_STEPS
        expected_rows = (
            DEFAULT_PREFILL_TOKENS if shape == "prefill" else PHASE6_DECODE_STEPS
        )
        fields = {
            name: int(value.get(name, -1))
            for name in (
                "calls",
                "rows",
                "input_low",
                "input_high",
                "output_low",
                "output_high",
            )
        }
        if (
            fields["calls"] != expected_calls
            or fields["rows"] != expected_rows
            or any(fields[name] < 0 for name in fields)
        ):
            raise ValueError(f"{label}/{key} saturation call/row counts differ")
        calculated.calls += fields["calls"]
        calculated.rows += fields["rows"]
        calculated.input_low += fields["input_low"]
        calculated.input_high += fields["input_high"]
        calculated.output_low += fields["output_low"]
        calculated.output_high += fields["output_high"]
    if calculated.to_dict() != dict(totals):
        raise ValueError(f"{label} total saturation accounting is stale")


def validate_host_w16a16_manifest(
    manifest: Mapping[str, object],
    phase5_manifest: Mapping[str, object],
    phase5_root: str | Path,
    phase6_reference: Mapping[str, object],
    phase6_root: str | Path,
    artifact_root: str | Path,
) -> None:
    """Fail closed over one independent host-W16A16 diagnostic artifact."""

    validate_full_model_manifest(phase5_manifest)
    validate_correctness_manifest(phase6_reference, phase5_manifest, phase6_root)
    if (
        int(manifest.get("schema_version", -1)) != HOST_W16A16_SCHEMA
        or manifest.get("scope") != HOST_W16A16_SCOPE
        or manifest.get("emulation_contract") != emulation_contract()
    ):
        raise ValueError("host W16A16 manifest schema/scope/contract differs")
    if manifest.get("model") != phase5_manifest["model"]:
        raise ValueError("host W16A16 model contract differs from Phase 5")
    expected_schedule = {
        "batch_size": 1,
        "prefill_tokens": DEFAULT_PREFILL_TOKENS,
        "decode_calls": PHASE6_DECODE_STEPS,
        "teacher_tokens": DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS,
        "prediction_count": PHASE6_DECODE_STEPS + 1,
    }
    if (
        manifest.get("schedule") != expected_schedule
        or manifest.get("policies") != list(PHASE6_POLICIES)
        or manifest.get("token_modes") != list(PHASE6_MODES)
    ):
        raise ValueError("host W16A16 schedule/case contract differs")
    phase5_path = Path(phase5_root).resolve() / "manifest.json"
    phase6_path = Path(phase6_root).resolve() / "reference_manifest.json"
    expected_phase5 = {
        "manifest_sha256": sha256_bytes(canonical_json(phase5_manifest)),
        "manifest_file_sha256": sha256_file(phase5_path),
        "weight_profile": WEIGHT_PROFILE_ALL_W16A16,
    }
    expected_phase6 = {
        "manifest_sha256": sha256_bytes(canonical_json(phase6_reference)),
        "manifest_file_sha256": sha256_file(phase6_path),
    }
    if manifest.get("phase5") != expected_phase5:
        raise ValueError("host W16A16 Phase-5 binding is stale")
    if manifest.get("phase6_bf16_reference") != expected_phase6:
        raise ValueError("host W16A16 BF16-reference binding is stale")
    artifact = Path(artifact_root).resolve()
    input_descriptor = manifest.get("evaluation_input")
    if not isinstance(input_descriptor, Mapping):
        raise ValueError("host W16A16 evaluation input descriptor is missing")
    if (
        input_descriptor.get("path") != "evaluation/input_ids.i32"
        or input_descriptor.get("dtype") != "INT32_LE"
        or input_descriptor.get("shape")
        != [DEFAULT_PREFILL_TOKENS + PHASE6_DECODE_STEPS]
    ):
        raise ValueError("host W16A16 evaluation input contract differs")
    verify_descriptor(artifact, input_descriptor, label="host W16A16 evaluation input")
    source_input = phase6_reference["dataset_provenance"]["evaluation"][
        "teacher_input_ids"
    ]
    if input_descriptor.get("sha256") != source_input.get("sha256"):
        raise ValueError("host W16A16 evaluation tokens differ from Phase 6")

    verification = manifest.get("weight_verification")
    if not isinstance(verification, Mapping):
        raise ValueError("host W16A16 weight verification is missing")
    expected_specs = build_linear_specs(phase5_manifest, phase5_root)
    expected_by_key = {spec.weight_key: spec for spec in expected_specs}
    records = verification.get("weights")
    expected_bytes = sum(
        int(spec.weight_descriptor["bytes"]) for spec in expected_specs
    )
    if (
        int(verification.get("unique_weights", -1)) != len(expected_specs)
        or int(verification.get("source_bytes", -1)) != expected_bytes
        or not isinstance(records, Mapping)
        or set(records) != set(expected_by_key)
    ):
        raise ValueError("host W16A16 weight-verification coverage differs")
    for key, record in records.items():
        spec = expected_by_key[key]
        descriptor = spec.weight_descriptor
        expected_record = {
            "source_path": str(descriptor["path"]),
            "source_bytes": int(descriptor["bytes"]),
            "source_sha256": str(descriptor["sha256"]),
            "shape": list(descriptor["shape"]),
            "scale_count": int(descriptor["shape"][0]),
            "scale_sha256": spec.scale_sha256,
        }
        if record != expected_record:
            raise ValueError(f"host W16A16 weight verification differs for {key}")

    cases = manifest.get("cases")
    if not isinstance(cases, Mapping) or set(cases) != _expected_case_keys():
        raise ValueError("host W16A16 case coverage differs")
    for key, case in cases.items():
        if not isinstance(case, Mapping):
            raise ValueError(f"host W16A16 case {key} is invalid")
        bound = dict(case)
        bound["hidden_size"] = int(phase5_manifest["model"]["hidden_size"])
        bound["vocab_size"] = int(phase5_manifest["model"]["vocab_size"])
        _validate_case_descriptors(bound, key=key, artifact_root=artifact)
        saturation = case.get("activation_saturation")
        if not isinstance(saturation, Mapping):
            raise ValueError(f"host W16A16 case {key} saturation data is missing")
        _validate_saturation(
            saturation, phase5_manifest, label=f"host W16A16 {key}"
        )


def _aggregate_tensor_metrics(
    values: Mapping[str, Mapping[str, object]]
) -> dict[str, object]:
    if not values:
        raise ValueError("cannot aggregate an empty tensor metric set")
    return {
        "count": len(values),
        "cosine_mean": float(
            np.mean([float(value["cosine_mean"]) for value in values.values()])
        ),
        "cosine_min": min(float(value["cosine_min"]) for value in values.values()),
        "relative_rms_mean": float(
            np.mean([float(value["relative_rms_mean"]) for value in values.values()])
        ),
        "relative_rms_max": max(
            float(value["relative_rms_max"]) for value in values.values()
        ),
        "max_absolute": max(float(value["max_absolute"]) for value in values.values()),
    }


def _compare_reference_cases(
    expected_cases: Mapping[str, object],
    expected_root: Path,
    actual_cases: Mapping[str, object],
    actual_root_for_key,
    *,
    actual_is_device: bool,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for policy in PHASE6_POLICIES:
        teacher_key = case_key(policy, "teacher")
        expected = expected_cases[teacher_key]
        actual_case = actual_cases[teacher_key]
        actual_root = actual_root_for_key(teacher_key)
        actual = actual_case["outputs"] if actual_is_device else actual_case
        by_step: dict[str, object] = {}
        by_checkpoint: dict[str, object] = {}
        expected_logits: list[np.ndarray] = []
        actual_logits: list[np.ndarray] = []
        for step in phase6_steps():
            lhs = load_descriptor_array(
                expected_root,
                expected["logits"][step],
                label=f"comparison expected {teacher_key}/{step}",
            )
            rhs = load_descriptor_array(
                actual_root,
                actual["logits"][step],
                label=f"comparison actual {teacher_key}/{step}",
            )
            by_step[step] = per_row_metrics(lhs, rhs)
            expected_logits.append(lhs)
            actual_logits.append(rhs)
        for checkpoint in expected_checkpoint_keys():
            lhs = load_descriptor_array(
                expected_root,
                expected["layer_hidden"][checkpoint],
                label=f"comparison expected {teacher_key}/{checkpoint}",
            )
            rhs = load_descriptor_array(
                actual_root,
                actual["layer_hidden"][checkpoint],
                label=f"comparison actual {teacher_key}/{checkpoint}",
            )
            by_checkpoint[checkpoint] = per_row_metrics(lhs, rhs)
        result[teacher_key] = {
            "logits": {
                "by_step": by_step,
                "summary": _aggregate_tensor_metrics(by_step),
            },
            "layer_hidden": {
                "by_checkpoint": by_checkpoint,
                "summary": _aggregate_tensor_metrics(by_checkpoint),
            },
            "argmax": argmax_agreement_metrics(
                np.concatenate(expected_logits, axis=0),
                np.concatenate(actual_logits, axis=0),
            ),
        }

        greedy_key = case_key(policy, "greedy")
        expected = expected_cases[greedy_key]
        actual_case = actual_cases[greedy_key]
        actual_root = actual_root_for_key(greedy_key)
        actual = actual_case["outputs"] if actual_is_device else actual_case
        lhs = load_descriptor_array(
            expected_root,
            expected["predicted_tokens"],
            label=f"comparison expected {greedy_key} tokens",
        ).reshape(-1)
        rhs = load_descriptor_array(
            actual_root,
            actual["predicted_tokens"],
            label=f"comparison actual {greedy_key} tokens",
        ).reshape(-1)
        result[greedy_key] = {"generated_tokens": token_agreement_metrics(lhs, rhs)}
    return result


def _w16_cache_policy_effect(
    cases: Mapping[str, object], root: Path
) -> dict[str, object]:
    fp16 = cases[case_key("fp16", "teacher")]
    turbo = cases[case_key("tq4-lm-wht", "teacher")]
    by_step: dict[str, object] = {}
    expected_logits: list[np.ndarray] = []
    actual_logits: list[np.ndarray] = []
    for step in phase6_steps():
        lhs = load_descriptor_array(
            root, fp16["logits"][step], label=f"W16 FP16/{step} logits"
        )
        rhs = load_descriptor_array(
            root, turbo["logits"][step], label=f"W16 TurboQuant/{step} logits"
        )
        by_step[step] = per_row_metrics(lhs, rhs)
        expected_logits.append(lhs)
        actual_logits.append(rhs)
    fp16_tokens = load_descriptor_array(
        root,
        cases[case_key("fp16", "greedy")]["predicted_tokens"],
        label="W16 FP16 greedy tokens",
    ).reshape(-1)
    turbo_tokens = load_descriptor_array(
        root,
        cases[case_key("tq4-lm-wht", "greedy")]["predicted_tokens"],
        label="W16 TurboQuant greedy tokens",
    ).reshape(-1)
    return {
        "logits": {
            "by_step": by_step,
            "summary": _aggregate_tensor_metrics(by_step),
        },
        "argmax": argmax_agreement_metrics(
            np.concatenate(expected_logits, axis=0),
            np.concatenate(actual_logits, axis=0),
        ),
        "generated_tokens": token_agreement_metrics(fp16_tokens, turbo_tokens),
        "diagnostic_only": True,
    }


def build_host_w16a16_metrics(
    manifest: Mapping[str, object],
    phase5_manifest: Mapping[str, object],
    phase5_root: str | Path,
    phase6_reference: Mapping[str, object],
    phase6_root: str | Path,
    artifact_root: str | Path,
    *,
    device_index: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Compare BF16 host, W16A16-emulated host, and optional S26 outputs."""

    validate_host_w16a16_manifest(
        manifest,
        phase5_manifest,
        phase5_root,
        phase6_reference,
        phase6_root,
        artifact_root,
    )
    host_root = Path(artifact_root).resolve()
    bf16_root = Path(phase6_root).resolve()
    comparisons = {
        "host_bf16_vs_host_w16a16": _compare_reference_cases(
            phase6_reference["references"],
            bf16_root,
            manifest["cases"],
            lambda _key: host_root,
            actual_is_device=False,
        )
    }
    device_binding: dict[str, object] | None = None
    if device_index is not None:
        if (
            int(device_index.get("schema_version", -1))
            != PHASE6_DEVICE_INDEX_SCHEMA
            or set(device_index.get("cases", {})) != _expected_case_keys()
            or device_index.get("phase5_manifest_sha256")
            != manifest["phase5"]["manifest_sha256"]
            or device_index.get("reference_manifest_sha256")
            != manifest["phase6_bf16_reference"]["manifest_sha256"]
            or device_index.get("device")
            != {"product_model": "SM-S948N", "soc_model": "SM8850"}
        ):
            raise ValueError("S26 device index is stale for the emulation comparison")

        def device_root(key: str) -> Path:
            root = Path(str(device_index["cases"][key].get("artifact_root", "")))
            if not root.is_absolute() or root.is_symlink() or not root.is_dir():
                raise ValueError(f"S26 case {key} artifact root is invalid")
            return root.resolve()

        comparisons["host_w16a16_vs_s26"] = _compare_reference_cases(
            manifest["cases"],
            host_root,
            device_index["cases"],
            device_root,
            actual_is_device=True,
        )
        device_binding = {
            "device": device_index["device"],
            "index_sha256": sha256_bytes(canonical_json(device_index)),
        }
    return {
        "schema_version": HOST_W16A16_METRICS_SCHEMA,
        "scope": HOST_W16A16_METRICS_SCOPE,
        "diagnostic_only": True,
        "strict_phase6_gate_changed": False,
        "host_manifest_sha256": sha256_bytes(canonical_json(manifest)),
        "phase6_bf16_reference_sha256": manifest["phase6_bf16_reference"][
            "manifest_sha256"
        ],
        "device_binding": device_binding,
        "comparisons": comparisons,
        "host_w16a16_cache_policy_effect": _w16_cache_policy_effect(
            manifest["cases"], host_root
        ),
    }


__all__ = [
    "HOST_W16A16_SCHEMA",
    "HOST_W16A16_METRICS_SCHEMA",
    "HOST_W16A16_SCOPE",
    "HOST_W16A16_METRICS_SCOPE",
    "A16_QMIN",
    "A16_QMAX",
    "W16_QMIN",
    "W16_QMAX",
    "AffineEncoding",
    "LinearGraphEncoding",
    "LinearSpec",
    "SaturationStats",
    "W16A16Controller",
    "W16A16EmulatedLinear",
    "Float32OutputEmbedding",
    "emulation_contract",
    "round_half_away_from_zero",
    "a16_quantize_dequantize",
    "w16_row_scales",
    "w16_quantize_dequantize",
    "weight_scale_sha256",
    "build_linear_specs",
    "install_w16a16_emulation",
    "validate_host_w16a16_manifest",
    "build_host_w16a16_metrics",
]
