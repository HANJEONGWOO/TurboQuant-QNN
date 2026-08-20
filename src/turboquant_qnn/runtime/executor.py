"""Linear execution interfaces used by runtime and reference harnesses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as functional


@runtime_checkable
class Executor(Protocol):
    """Runs one routed linear op ``y = x @ weight.T + bias``.

    Implementations stand in for the accelerated projection/MLP path.  The op is
    identified by its fully qualified module name (for example
    ``model.layers.3.self_attn.q_proj``) so a backend can look up a matching
    pre-built graph.
    """

    def run(
        self, op: str, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor: ...


@dataclass
class TorchExecutor:
    """Reference executor: evaluates each routed op in native PyTorch.

    It is numerically identical to the unrouted ``nn.Linear`` path (both call
    ``F.linear``), so a hybrid run through this executor must reproduce the
    reference logits bit-for-bit.  That makes it the correctness anchor the QNN
    backends are later diffed against.
    """

    record_calls: bool = False
    calls: list[str] = field(default_factory=list)

    def run(
        self, op: str, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        if self.record_calls:
            self.calls.append(op)
        return functional.linear(x, weight, bias)

    def reset(self) -> None:
        self.calls.clear()
