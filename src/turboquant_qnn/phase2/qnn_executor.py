from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .qnn_env import QnnEnv

_BUILDER = Path(__file__).with_name("_dlc_builder.py")

#: ``(op, rows, in_features) -> [rows, in_features]`` float32 calibration activations.
CalibrationProvider = Callable[[str, int, int], np.ndarray]


def _safe(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")


@dataclass
class _Graph:
    dlc: Path
    out_features: int


class QnnLinearExecutor:
    """Executor that runs each linear op through the QAIRT x86 QNN backend.

    Every routed op is compiled once to a baked-weight DLC and then executed with
    ``qnn-net-run``.  The activation is flattened to ``[M, K]`` for a 2D Gemm and
    reshaped back on return, so the op is a drop-in for the reference
    ``TorchExecutor`` -- only the arithmetic moves to QNN.

    This is the FP32/x86 correctness backend for Milestone B1; it is deliberately
    simple (one subprocess per op) rather than fast.

    Cache identity
    --------------
    The on-disk DLC name embeds a digest of everything that changes the artifact:
    weight and bias bytes, the quantization recipe (``weight_bits``/``act_bits``/
    ``per_row``/``param_calibration``/``param_schema``), the SDK version, and the
    calibration identity.  Changing any of them therefore produces a new file
    instead of silently reusing a stale one.

    Calibration (quantized runs only)
    ---------------------------------
    Activation encodings are frozen into the DLC at build time.  With no
    ``calibration_provider`` the **first activation seen for a given (op, M)**
    becomes the calibration set, and the cached DLC -- including its activation
    range -- is reused for every later input of that shape.  That is
    self-calibration: it flatters accuracy on the calibrating input and can clip
    later out-of-range inputs.  Pass ``calibration_provider`` to calibrate on
    held-out data instead; its digest participates in the cache key.
    """

    def __init__(
        self,
        env: QnnEnv,
        cache_dir: str | Path,
        *,
        weight_bits: int | None = None,
        act_bits: int = 16,
        per_row: bool = True,
        param_calibration: str = "min-max",
        param_schema: str = "symmetric",
        calibration_provider: CalibrationProvider | None = None,
        backend: str | None = None,
        verbose: bool = False,
    ) -> None:
        self.env = env
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Per-process scratch so concurrent runs sharing a cache_dir cannot
        # overwrite each other's x.raw / out/ directory.
        self.work_dir = self.cache_dir / f"_work-{os.getpid()}"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.per_row = per_row
        self.param_calibration = param_calibration
        self.param_schema = param_schema
        self.calibration_provider = calibration_provider
        # Quantized (fixed-point) graphs run on HTP; float graphs run on CPU.
        if backend is None:
            backend = "libQnnHtp.so" if weight_bits else "libQnnCpu.so"
        self.backend_path = env.backend(backend)
        self.net_run = env.tool("qnn-net-run")
        self.verbose = verbose
        # Keyed by (op, rows, weight-content digest) so swapping weights on the
        # same op name cannot silently reuse the previous graph.
        self._graphs: dict[tuple[str, int, str], _Graph] = {}
        # id(weight) -> (weight, bias, digest). The tensors are kept alive on
        # purpose: without a strong reference a freed tensor's id/address can be
        # recycled by a different tensor and the digest would go stale.
        self._digests: dict[int, tuple[object, object, str]] = {}
        self.builds = 0
        self.runs = 0

    @property
    def recipe(self) -> str:
        """Everything except the weights that determines the built artifact."""

        bits = f"w{self.weight_bits}a{self.act_bits}" if self.weight_bits else "fp32"
        return (
            f"{bits}|per_row={int(self.per_row)}|cal={self.param_calibration}"
            f"|schema={self.param_schema}|sdk={self.env.sdk_root.name}"
        )

    @property
    def cache_nbytes(self) -> int:
        """Total size of cached DLCs; this cache has no bound, so watch it grow."""

        return sum(p.stat().st_size for p in self.cache_dir.glob("*.dlc"))

    # -- Executor protocol ---------------------------------------------------
    def run(
        self, op: str, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        in_features = x.shape[-1]
        rows = x.numel() // in_features
        leading = tuple(x.shape[:-1])
        x2d = x.reshape(rows, in_features).to(torch.float32).cpu().contiguous().numpy()

        graph = self._ensure_graph(op, rows, weight, bias, x2d)
        y2d = self._execute(graph, x2d)

        out = torch.from_numpy(y2d).reshape(*leading, graph.out_features)
        return out.to(dtype=x.dtype, device=x.device)

    # -- graph build / cache -------------------------------------------------
    def _tensor_arrays(
        self, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> tuple[np.ndarray, np.ndarray]:
        weight_np = weight.detach().to(torch.float32).cpu().contiguous().numpy()
        bias_np = (
            bias.detach().to(torch.float32).cpu().contiguous().numpy()
            if bias is not None
            else np.zeros(0, dtype=np.float32)
        )
        return weight_np, bias_np

    def _weight_digest(self, weight: torch.Tensor, bias: torch.Tensor | None) -> str:
        """Content digest of (weight, bias), memoized per live tensor object.

        Hashing identifies the weights unambiguously; memoizing on ``id`` keeps
        the cost to once per tensor. The entry holds the tensors so their ids
        cannot be recycled while memoized.
        """

        entry = self._digests.get(id(weight))
        if entry is not None and entry[0] is weight and entry[1] is bias:
            return entry[2]
        weight_np, bias_np = self._tensor_arrays(weight, bias)
        digest = hashlib.sha1(weight_np.tobytes())
        digest.update(bias_np.tobytes())
        value = digest.hexdigest()
        self._digests[id(weight)] = (weight, bias, value)
        return value

    def _ensure_graph(
        self,
        op: str,
        rows: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        live_activation: np.ndarray,
    ) -> _Graph:
        content = self._weight_digest(weight, bias)
        key = (op, rows, content)
        cached = self._graphs.get(key)
        if cached is not None:
            return cached

        weight_np, bias_np = self._tensor_arrays(weight, bias)

        calib_np: np.ndarray | None = None
        calib_id = "none"
        if self.weight_bits:
            if self.calibration_provider is not None:
                calib_np = np.asarray(
                    self.calibration_provider(op, rows, int(weight_np.shape[1])),
                    dtype=np.float32,
                )
                if calib_np.shape != (rows, weight_np.shape[1]):
                    raise ValueError(
                        f"calibration_provider returned {calib_np.shape}, "
                        f"expected {(rows, weight_np.shape[1])} for {op}"
                    )
                calib_id = "held-out:" + hashlib.sha1(calib_np.tobytes()).hexdigest()[:8]
            else:
                calib_np = live_activation.astype(np.float32)
                # Self-calibration: the encodings are frozen from THIS activation,
                # so the activation itself is part of the artifact's identity. A
                # different input must not silently reuse the previous ranges --
                # it rebuilds instead. Supply calibration_provider for a stable
                # (held-out) key that does not rebuild per input.
                calib_id = "live:" + hashlib.sha1(calib_np.tobytes()).hexdigest()[:8]

        digest = hashlib.sha1(content.encode("utf-8"))
        digest.update(self.recipe.encode("utf-8"))
        digest.update(calib_id.encode("utf-8"))
        key_hash = digest.hexdigest()[:12]

        tag = f"w{self.weight_bits}a{self.act_bits}" if self.weight_bits else "fp32"
        dlc = self.cache_dir / f"{_safe(op)}_M{rows}_{tag}_{key_hash}.dlc"

        if not dlc.exists():
            self._build(op, rows, weight_np, bias_np, calib_np, dlc)
        graph = _Graph(dlc=dlc, out_features=int(weight_np.shape[0]))
        self._graphs[key] = graph
        return graph

    def _build(
        self,
        op: str,
        rows: int,
        weight_np: np.ndarray,
        bias_np: np.ndarray,
        calib_np: np.ndarray | None,
        dlc: Path,
    ) -> None:
        self.builds += 1
        tag = f"W{self.weight_bits}A{self.act_bits}" if self.weight_bits else "FP32"
        if self.verbose:
            print(f"[qnn] build DLC {op} M={rows} {tag} -> {dlc.name}", flush=True)

        # Build into a private temporary path and publish atomically, so an
        # interrupted or failed build never leaves a partial DLC in the cache.
        npz = dlc.with_suffix(f".{os.getpid()}.npz")
        tmp_dlc = dlc.with_suffix(f".{os.getpid()}.tmp")
        payload = {"weight": weight_np, "bias": bias_np, "m": np.int64(rows)}
        if calib_np is not None:
            payload["calib"] = calib_np
        try:
            np.savez(npz, **payload)
            cmd = [
                str(self.env.builder_python),
                str(_BUILDER),
                "--npz",
                str(npz),
                "--out",
                str(tmp_dlc),
                "--sdk-root",
                str(self.env.sdk_root),
            ]
            if self.weight_bits:
                cmd += [
                    "--weight-bits",
                    str(self.weight_bits),
                    "--act-bits",
                    str(self.act_bits),
                    "--param-calibration",
                    self.param_calibration,
                    "--param-schema",
                    self.param_schema,
                ]
                if not self.per_row:
                    cmd.append("--no-per-row")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0 or not tmp_dlc.exists():
                raise RuntimeError(
                    f"DLC build failed for {op} (rc={result.returncode})\n"
                    f"stdout:\n{result.stdout[-1500:]}\nstderr:\n{result.stderr[-1500:]}"
                )
            os.replace(tmp_dlc, dlc)
        finally:
            npz.unlink(missing_ok=True)
            tmp_dlc.unlink(missing_ok=True)

    # -- execution -----------------------------------------------------------
    def _execute(self, graph: _Graph, x2d: np.ndarray) -> np.ndarray:
        self.runs += 1
        out_dir = self.work_dir / "out"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        x_raw = self.work_dir / "x.raw"
        x2d.astype(np.float32).tofile(x_raw)
        input_list = self.work_dir / "input_list.txt"
        input_list.write_text(f"x:={x_raw}\n")

        result = subprocess.run(
            [
                str(self.net_run),
                "--dlc_path",
                str(graph.dlc),
                "--backend",
                str(self.backend_path),
                "--input_list",
                str(input_list),
                "--output_dir",
                str(out_dir),
            ],
            env=self.env.process_env(),
            capture_output=True,
            text=True,
        )
        outputs = sorted(out_dir.glob("Result_0/*.raw")) if out_dir.exists() else []
        if result.returncode != 0 or not outputs:
            raise RuntimeError(
                f"qnn-net-run failed (rc={result.returncode})\n"
                f"stdout:\n{result.stdout[-1500:]}\nstderr:\n{result.stderr[-1500:]}"
            )
        rows = x2d.shape[0]
        flat = np.fromfile(outputs[0], dtype=np.float32)
        expected = rows * graph.out_features
        if flat.size != expected:
            raise RuntimeError(
                f"qnn-net-run returned {flat.size} values, expected {expected} "
                f"for [{rows}, {graph.out_features}]"
            )
        return flat.reshape(rows, graph.out_features)
