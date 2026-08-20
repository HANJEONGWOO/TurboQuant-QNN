"""Canonical runtime surface for TurboQuant QNN deployment."""

from .attention import (
    CURRENT_PACKED,
    EXACT_CURRENT,
    CustomAttentionRouter,
    turboquant_attention,
    turboquant_cache_only_attention,
)
from .device_kv import DeviceKVLayout, inspect_device_kv_cache
from .executor import Executor, TorchExecutor
from .layout import SharedKVLayout
from .qnn_env import QnnEnv
from .qnn_executor import QnnLinearExecutor
from .routing import DEFAULT_TARGETS, HybridRouter, RoutedOp
from .runner import HybridResult, hybrid_forward, reference_logits

from .profiles import RUNTIME_PROFILES, RuntimeProfile, normalize_runtime_argv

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
    "RUNTIME_PROFILES",
    "RuntimeProfile",
    "normalize_runtime_argv",
]
