"""Phase 2: QNN graph (projection + MLP) with CPU TurboQuant attention.

This package hosts the hybrid execution harness that partitions a decoder
forward pass into two roles:

* linear projections (``q/k/v/o_proj``) and the MLP (``gate/up/down_proj``)
  run through a pluggable :class:`~turboquant_qnn.phase2.executor.Executor`
  (PyTorch reference now, a QNN/HTP backend later);
* attention -- RoPE, the score/softmax/weighted-value computation, and the
  TurboQuant KV cache from phase 1 -- stays on the CPU model.

The :class:`~turboquant_qnn.phase2.layout.SharedKVLayout` contract keeps the
projection output and the CPU cache input interchangeable, and the runner
verifies end-to-end output correctness against the unrouted reference.
"""

from .attention import (
    CURRENT_PACKED,
    EXACT_CURRENT,
    CustomAttentionRouter,
    turboquant_attention,
    turboquant_cache_only_attention,
)
from .executor import Executor, TorchExecutor
from .layout import SharedKVLayout
from .device_kv import DeviceKVLayout, inspect_device_kv_cache
from .qnn_env import QnnEnv
from .qnn_executor import QnnLinearExecutor
from .routing import DEFAULT_TARGETS, HybridRouter, RoutedOp
from .runner import HybridResult, hybrid_forward, reference_logits

__all__ = [
    "CustomAttentionRouter",
    "CURRENT_PACKED",
    "EXACT_CURRENT",
    "turboquant_attention",
    "turboquant_cache_only_attention",
    "Executor",
    "TorchExecutor",
    "SharedKVLayout",
    "DeviceKVLayout",
    "inspect_device_kv_cache",
    "QnnEnv",
    "QnnLinearExecutor",
    "DEFAULT_TARGETS",
    "HybridRouter",
    "RoutedOp",
    "HybridResult",
    "hybrid_forward",
    "reference_logits",
]
