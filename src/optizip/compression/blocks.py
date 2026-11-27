"""Residual 1-D convolution blocks that halve the sequence length."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """Residual block that divides the sequence length by 2.

    Main path: Conv1d(k, stride=1) -> GroupNorm -> GELU -> Conv1d(3, stride=2)
    -> GroupNorm.  Skip path: adaptive average pooling.  Output: GELU(main + skip).
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        norm_groups: int = 1,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.norm1 = nn.GroupNorm(norm_groups, channels, dtype=dtype, device=device)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            3,
            stride=2,
            padding=1,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.norm2 = nn.GroupNorm(norm_groups, channels, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L] -> [B, C, ceil(L / 2)]
        if x.shape[-1] % 2:
            x = F.pad(x, (0, 1))
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.gelu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        skip = F.adaptive_avg_pool1d(x, out.shape[-1])
        return F.gelu(out + skip)


class BottleneckResidualConvBlock(nn.Module):
    """Bottleneck variant (hidden -> mid -> hidden) of :class:`ResidualConvBlock`."""

    def __init__(
        self,
        channels: int,
        mid_channels: int,
        kernel_size: int = 5,
        norm_groups: int = 1,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            channels,
            mid_channels,
            kernel_size,
            stride=1,
            padding=kernel_size // 2,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.norm1 = nn.GroupNorm(norm_groups, mid_channels, dtype=dtype, device=device)
        self.conv2 = nn.Conv1d(
            mid_channels,
            channels,
            3,
            stride=2,
            padding=1,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.norm2 = nn.GroupNorm(norm_groups, channels, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2:
            x = F.pad(x, (0, 1))
        out = self.conv2(F.gelu(self.norm1(self.conv1(x))))
        out = self.norm2(out)
        skip = F.adaptive_avg_pool1d(x, out.shape[-1])
        return F.gelu(out + skip)
