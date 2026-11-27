"""Stack of residual blocks that reduce the sequence length by ``2 ** n_blocks``."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import BottleneckResidualConvBlock, ResidualConvBlock


class HierarchicalEncoder(nn.Module):
    """Stack of ``n_blocks`` length-halving blocks.

    Args:
        hidden: embedding dimension (5120 for Qwen3.8-27B).
        n_blocks: number of blocks (2 -> 4x, 3 -> 8x, 4 -> 16x).
        kernel_size: kernel of the first conv of each block (must be odd).
        mid_channels: if set and != hidden, use bottleneck blocks.
        norm_groups: groups for the GroupNorm layers.
    """

    def __init__(
        self,
        hidden: int,
        n_blocks: int = 3,
        kernel_size: int = 5,
        mid_channels: int | None = None,
        norm_groups: int = 1,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.kernel_size = kernel_size
        self.mid_channels = mid_channels or hidden
        self.norm_groups = norm_groups

        if self.mid_channels == hidden:
            self.blocks = nn.ModuleList(
                [
                    ResidualConvBlock(
                        hidden,
                        kernel_size,
                        norm_groups=norm_groups,
                        dtype=dtype,
                        device=device,
                    )
                    for _ in range(n_blocks)
                ]
            )
        else:
            self.blocks = nn.ModuleList(
                [
                    BottleneckResidualConvBlock(
                        hidden,
                        self.mid_channels,
                        kernel_size,
                        norm_groups=norm_groups,
                        dtype=dtype,
                        device=device,
                    )
                    for _ in range(n_blocks)
                ]
            )

    @staticmethod
    def output_length(length: int, n_blocks: int) -> int:
        for _ in range(n_blocks):
            length = (length + 1) // 2
        return length

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        # embeds: [B, L, H] -> [B, ceil(L / 2^n), H]
        x = embeds.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return x.transpose(1, 2)
