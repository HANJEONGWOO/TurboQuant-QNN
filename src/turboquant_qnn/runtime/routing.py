"""Module routing helpers for runtime and reference execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch.nn as nn

from .executor import Executor
from .layout import SharedKVLayout

_ATTN_QKV = ("q_proj", "k_proj", "v_proj")
_ATTN_O = ("o_proj",)
_MLP = ("gate_proj", "up_proj", "down_proj")

#: Linear ops routed to the executor by default: attention projections + MLP.
DEFAULT_TARGETS: tuple[str, ...] = _ATTN_QKV + _ATTN_O + _MLP

_MISSING = object()


def _classify(suffix: str) -> str:
    if suffix in _ATTN_QKV:
        return "attn_qkv"
    if suffix in _ATTN_O:
        return "attn_o"
    if suffix in _MLP:
        return "mlp"
    return "other"


@dataclass
class RoutedOp:
    """One linear op whose compute is redirected to an :class:`Executor`."""

    name: str
    module: nn.Linear
    suffix: str
    kind: str


class HybridRouter:
    """Redirect a decoder's projection/MLP linear ops through an executor.

    The original ``nn.Linear`` objects are preserved -- only their ``forward``
    compute is intercepted -- so their weights stay reachable for a later QNN
    export while attention/RoPE/norm keep running on the CPU model.

    When a :class:`SharedKVLayout` is supplied, every ``k_proj``/``v_proj``
    output is validated against the projection-boundary contract on each call.
    """

    def __init__(
        self,
        model: nn.Module,
        executor: Executor,
        *,
        targets: tuple[str, ...] = DEFAULT_TARGETS,
        layout: SharedKVLayout | None = None,
        predicate: Callable[[str], bool] | None = None,
    ) -> None:
        self.model = model
        self.executor = executor
        self.targets = tuple(targets)
        self.layout = layout
        self.predicate = predicate
        self.ops: dict[str, RoutedOp] = {}
        self._saved_forward: dict[str, object] = {}
        self._installed = False

    def _match(self, qualified_name: str) -> str | None:
        leaf = qualified_name.rsplit(".", 1)[-1]
        if leaf not in self.targets:
            return None
        if self.predicate is not None and not self.predicate(qualified_name):
            return None
        return leaf

    def install(self) -> "HybridRouter":
        if self._installed:
            raise RuntimeError("router is already installed")
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            suffix = self._match(name)
            if suffix is None:
                continue
            op = RoutedOp(name=name, module=module, suffix=suffix, kind=_classify(suffix))
            self.ops[name] = op
            # Preserve any pre-existing instance-level forward so removal is exact.
            self._saved_forward[name] = module.__dict__.get("forward", _MISSING)
            module.forward = self._make_forward(op)
        if not self.ops:
            raise RuntimeError(
                f"no linear ops matched routing targets {self.targets}; "
                "check the model architecture"
            )
        self._installed = True
        return self

    def _make_forward(self, op: RoutedOp) -> Callable:
        executor = self.executor
        module = op.module
        op_name = op.name
        validate = self.layout is not None and op.suffix in ("k_proj", "v_proj")
        layout = self.layout

        def forward(x):
            out = executor.run(op_name, x, module.weight, module.bias)
            if validate:
                layout.validate_projection_output(out, name=f"{op_name} output")
            return out

        return forward

    def remove(self) -> None:
        if not self._installed:
            return
        for name, saved in self._saved_forward.items():
            module = self.ops[name].module
            if saved is _MISSING:
                # Drop the instance override so the class method is exposed again.
                module.__dict__.pop("forward", None)
            else:
                module.forward = saved
        self._saved_forward.clear()
        self._installed = False

    def __enter__(self) -> "HybridRouter":
        return self.install()

    def __exit__(self, *exc_info) -> bool:
        self.remove()
        return False
