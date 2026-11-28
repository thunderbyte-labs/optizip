"""Adapter seam (LoRA reserved for the next stage)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AdapterSpec:
    enabled: bool = False
    kind: str = "lora"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    layers: int | tuple[int, ...] = 6
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    include_ffn: bool = False


def apply_adapters(backbone, spec: AdapterSpec) -> int:
    """Apply adapters to the frozen backbone.

    The seam exists now so Stage B can be added without touching the runner.
    LoRA itself is intentionally not implemented yet.
    """
    if not spec.enabled:
        return 0
    raise NotImplementedError(
        "LoRA adapters are prepared but not implemented yet; "
        "run prefix_only / capacity_recon for now."
    )
