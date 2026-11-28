"""LoRA adapters injected into the frozen Qwen decoder.

Qwen3.8-27B uses hybrid attention: layers are either ``linear_attention``
(``in_proj_qkv`` / ``in_proj_z`` / ``out_proj``) or ``full_attention``
(``q_proj`` / ``k_proj`` / ``v_proj`` / ``o_proj``).  The adapter therefore
targets modules by suffix and selects layers by index; callers choose which
projections matter for their layer selection.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
import torch.nn as nn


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

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["layers"] = list(self.layer_indices())
        data["targets"] = list(self.effective_targets())
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdapterSpec":
        layers = data.get("layers", 6)
        if isinstance(layers, list):
            layers = tuple(int(index) for index in layers)
        targets = tuple(data.get("targets", ()))
        return cls(
            enabled=bool(data.get("enabled", True)),
            kind=str(data.get("kind", "lora")),
            rank=int(data.get("rank", 16)),
            alpha=int(data.get("alpha", 32)),
            dropout=float(data.get("dropout", 0.0)),
            layers=layers,
            targets=targets,
            include_ffn=bool(data.get("include_ffn", False)),
        )

    def layer_indices(self) -> tuple[int, ...]:
        if isinstance(self.layers, int):
            return tuple(range(self.layers))
        return tuple(int(index) for index in self.layers)

    def effective_targets(self) -> tuple[str, ...]:
        targets = list(self.targets)
        if self.include_ffn:
            for name in ("gate_proj", "up_proj", "down_proj"):
                if name not in targets:
                    targets.append(name)
        return tuple(targets)


def _backbone_layers(backbone: nn.Module) -> nn.ModuleList:
    candidates = (
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    )
    for path in candidates:
        module: Any = backbone
        for attribute in path:
            module = getattr(module, attribute, None)
            if module is None:
                break
        if isinstance(module, nn.ModuleList):
            return module
    raise ValueError(
        "cannot locate transformer layers on the backbone "
        "(expected model.language_model.layers)"
    )


class LoRALinear(nn.Module):
    """``y = base(x) + dropout(x) @ A^T @ B^T * alpha / rank``.

    ``B`` is zero-initialised, so a freshly wrapped layer is numerically
    identical to the base layer.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: int,
        dropout: float = 0.0,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        device = base_layer.weight.device
        param_dtype = dtype or base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(rank, self.in_features, device=device, dtype=param_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank, device=device, dtype=param_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.base_layer(x)
        delta = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return output + delta * self.scaling

    def merged_weight(self) -> torch.Tensor:
        """Return ``W + B @ A * scaling`` for inference/debugging."""
        weight = self.base_layer.weight
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return weight + delta.to(weight.dtype)


def _wrap_linear(
    parent: nn.Module,
    name: str,
    child: nn.Linear,
    *,
    spec: AdapterSpec,
) -> bool:
    wrapped = LoRALinear(
        child,
        rank=spec.rank,
        alpha=spec.alpha,
        dropout=spec.dropout,
    )
    setattr(parent, name, wrapped)
    return True


def _apply_recursive(
    module: nn.Module,
    *,
    spec: AdapterSpec,
    targets: frozenset[str],
) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            count += int(_wrap_linear(module, name, child, spec=spec))
        elif isinstance(child, LoRALinear):
            continue
        else:
            count += _apply_recursive(child, spec=spec, targets=targets)
    return count


def apply_adapters(backbone: nn.Module, spec: AdapterSpec) -> int:
    """Inject LoRA modules into ``backbone`` and return the module count."""
    if not spec.enabled:
        return 0
    if spec.kind != "lora":
        raise NotImplementedError(f"adapter kind={spec.kind!r} is not supported")

    layers = _backbone_layers(backbone)
    targets = frozenset(spec.effective_targets())
    count = 0
    for index in spec.layer_indices():
        if index < 0 or index >= len(layers):
            raise IndexError(
                f"LoRA layer index {index} out of range (backbone has {len(layers)} layers)"
            )
        count += _apply_recursive(layers[index], spec=spec, targets=targets)

    if count == 0:
        raise ValueError(
            "no modules matched the LoRA targets "
            f"{sorted(targets)} in layers {spec.layer_indices()}"
        )
    return count


def iter_lora_parameters(backbone: nn.Module) -> Iterable[tuple[str, nn.Parameter]]:
    for name, parameter in backbone.named_parameters():
        if "lora_" in name:
            yield name, parameter


def lora_state_dict(backbone: nn.Module) -> dict[str, torch.Tensor]:
    """Detached CPU state dict of every adapter parameter."""
    return {
        name: parameter.detach().to("cpu").clone()
        for name, parameter in iter_lora_parameters(backbone)
    }


def load_lora_state(backbone: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load adapter weights, rejecting mismatched target sets."""
    parameters = {name: parameter for name, parameter in iter_lora_parameters(backbone)}
    if not parameters:
        raise ValueError("the backbone has no LoRA parameters to load into")
    missing = sorted(set(parameters) - set(state))
    unexpected = sorted(set(state) - set(parameters))
    if missing or unexpected:
        raise ValueError(
            "LoRA state does not match the current adapters: "
            f"missing={missing[:3]}… unexpected={unexpected[:3]}…"
        )
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state[name].to(parameter.device, parameter.dtype))


__all__ = [
    "AdapterSpec",
    "LoRALinear",
    "apply_adapters",
    "iter_lora_parameters",
    "load_lora_state",
    "lora_state_dict",
]
