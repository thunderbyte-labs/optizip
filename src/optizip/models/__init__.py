"""Model-facing helpers and protocols."""

from .adapters import AdapterSpec, apply_adapters
from .protocol import PrefixLM
from .qwen import (
    DEFAULT_MODEL,
    QwenHierarchicalLM,
    QwenPrefixLM,
    load_backbone,
    strip_quant_wrappers,
)

__all__ = [
    "AdapterSpec",
    "DEFAULT_MODEL",
    "PrefixLM",
    "QwenHierarchicalLM",
    "QwenPrefixLM",
    "apply_adapters",
    "load_backbone",
    "strip_quant_wrappers",
]
