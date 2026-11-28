"""Optical adapter from the first experiment (896-d visual tokens -> LM space).

Kept as a shared adapter: it is a special case of the prefix projector
(RMSNorm -> Linear -> SiLU -> Linear, without the residual skip).
"""

from __future__ import annotations

import torch.nn as nn


class OpticalAdapter(nn.Module):
    """Project visual tokens (dim ``in_dim``) into the LM embedding space.

    ``Adapter(x) = W2 · SiLU(W1 · RMSNorm(x))``
    """

    def __init__(self, in_dim: int = 896, out_dim: int = 2048) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim, bias=False),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim, bias=False),
        )

    def forward(self, x):
        return self.proj(self.norm(x))
