"""Versioned checkpoint bundles for prefix (and, later, LoRA) components."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from optizip.compression import HierarchicalPrefix, PrefixSpec

FORMAT_VERSION = 1


def save_bundle(
    path: str | Path,
    *,
    prefix: HierarchicalPrefix,
    spec: PrefixSpec,
    config: dict[str, Any] | None = None,
    optimizer=None,
    scheduler=None,
    step: int = 0,
    phase: str | None = None,
    components: dict[str, Any] | None = None,
    adapter_spec: dict[str, Any] | None = None,
    lineage: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "kind": "optizip.checkpoint",
        "spec": spec.to_dict(),
        "components": components
        if components is not None
        else {"prefix": prefix.state_dict()},
        "adapter_spec": adapter_spec,
        "step": step,
        "phase": phase,
        "args": config,
        "lineage": lineage or {},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def save_legacy_compressor(
    path: str | Path,
    *,
    prefix: HierarchicalPrefix,
    spec: PrefixSpec,
) -> Path:
    """Write the pre-refactor ``compressor_final.pt`` format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "compressor": prefix.state_dict(),
        "n_blocks": spec.encoder.n_blocks,
        "hidden": spec.encoder.hidden,
    }
    torch.save(payload, path)
    return path


def load_payload(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def spec_from_payload(payload: dict[str, Any]) -> PrefixSpec | None:
    spec = payload.get("spec")
    return PrefixSpec.from_dict(spec) if spec is not None else None


def load_prefix_state(
    payload: dict[str, Any],
    *,
    components: tuple[str, ...] = ("prefix",),
) -> tuple[dict[str, torch.Tensor], PrefixSpec | None]:
    """Return ``(state_dict, spec)`` from a bundle or a legacy checkpoint."""
    if "components" in payload:
        if "prefix" not in components:
            raise ValueError(f"no prefix component requested in {components}")
        state = payload["components"].get("prefix")
        if state is None:
            raise ValueError("bundle has no 'prefix' component")
        return state, spec_from_payload(payload)
    if "compressor" in payload:  # legacy Stage A checkpoint
        return payload["compressor"], None
    raise ValueError("unsupported checkpoint format")


def load_lora_state(
    payload: dict[str, Any],
) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any] | None]:
    """Return ``(state_dict, adapter_spec)`` for the LoRA component, if any."""
    components = payload.get("components") or {}
    state = components.get("lora")
    if state is None:
        return None, None
    return state, payload.get("adapter_spec")


def save_lora_adapters(
    path: str | Path,
    *,
    state: dict[str, torch.Tensor],
    spec: dict[str, Any],
) -> Path:
    """Write a standalone adapter file (small, independent of the prefix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "kind": "optizip.lora",
        "spec": spec,
        "state_dict": state,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_lora_adapters(
    path: str | Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = load_payload(path)
    if payload.get("kind") != "optizip.lora":
        raise ValueError(f"{path}: not an optizip.lora file")
    return payload["state_dict"], payload.get("spec", {})
