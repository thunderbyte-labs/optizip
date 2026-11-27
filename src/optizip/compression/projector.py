"""Projection from compressed embeddings back to the LM embedding space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Projector(nn.Module):
    """RMSNorm -> Linear -> SiLU -> Linear, with an optional residual skip.

    The second linear layer is zero-initialised when ``zero_init`` is true.
    With the residual skip (``in_dim == out_dim``), the projector starts as the
    identity, which stabilises the warm-up.
    """

    def __init__(
        self,
        in_dim: int = 5120,
        out_dim: int | None = None,
        mid_dim: int | None = None,
        zero_init: bool = True,
        residual: bool | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim or in_dim
        self.mid_dim = mid_dim or self.out_dim
        self.zero_init = zero_init
        self.residual = (in_dim == self.out_dim) if residual is None else residual

        self.norm = nn.RMSNorm(in_dim, dtype=dtype, device=device)
        self.l1 = nn.Linear(
            in_dim, self.mid_dim, bias=False, dtype=dtype, device=device
        )
        self.l2 = nn.Linear(
            self.mid_dim, self.out_dim, bias=False, dtype=dtype, device=device
        )
        if zero_init:
            nn.init.zeros_(self.l2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.l2(F.silu(self.l1(self.norm(x))))
        return x + y if self.residual else y
