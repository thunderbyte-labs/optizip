"""Encodeur hiérarchique + projecteur pour Stage A.

Port de `ResidualConvBlock` de
`projects/bad-autoencoding/trainers/conv1d_residual.py`, adapté pour :
  - des longueurs de séquence variables (padding pair avant chaque downsample) ;
  - un nombre de blocs choisi selon le ratio de compression (2 = 4x, 3 = 8x, 4 = 16x) ;
  - une dimension cachée arbitraire (5120 pour Qwen3.8-27B).

Chaque bloc divise la longueur par 2 :
    Conv1d(k, s=1) -> GroupNorm -> GELU -> Conv1d(3, s=2) -> GroupNorm
    skip = AdaptiveAvgPool1d sur l'entrée
    sortie = GELU(main + skip)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """Bloc résiduel qui divise la longueur de séquence par 2."""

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
            channels, channels, kernel_size, stride=1, padding=kernel_size // 2,
            bias=False, dtype=dtype, device=device,
        )
        self.norm1 = nn.GroupNorm(norm_groups, channels, dtype=dtype, device=device)
        self.conv2 = nn.Conv1d(
            channels, channels, 3, stride=2, padding=1,
            bias=False, dtype=dtype, device=device,
        )
        self.norm2 = nn.GroupNorm(norm_groups, channels, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L] -> [B, C, ceil(L/2)]
        if x.shape[-1] % 2:
            x = F.pad(x, (0, 1))
        out = self.conv1(x)
        out = self.norm1(out)
        out = F.gelu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        skip = F.adaptive_avg_pool1d(x, out.shape[-1])
        return F.gelu(out + skip)


class HierarchicalEncoder(nn.Module):
    """Empilement de `n_blocks` blocs, chacun divisant la longueur par 2.

    Args:
        hidden: dimension des embeddings (5120 pour Qwen3.8-27B).
        n_blocks: nombre de blocs (2 -> 4x, 3 -> 8x, 4 -> 16x).
        kernel_size: noyau de la première conv de chaque bloc.
        mid_channels: si fourni et != hidden, encodeur « bottleneck »
            (conv1 hidden->mid, conv2 mid->hidden). None = fidèle au papier
            (canaux constants).
    """

    def __init__(
        self,
        hidden: int,
        n_blocks: int = 3,
        kernel_size: int = 5,
        mid_channels: int | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.mid_channels = mid_channels or hidden

        if self.mid_channels == hidden:
            self.blocks = nn.ModuleList(
                [ResidualConvBlock(hidden, kernel_size, dtype=dtype, device=device)
                 for _ in range(n_blocks)]
            )
        else:
            self.blocks = nn.ModuleList(
                [BottleneckResidualConvBlock(hidden, self.mid_channels, kernel_size,
                                             dtype=dtype, device=device)
                 for _ in range(n_blocks)]
            )

    @staticmethod
    def output_length(length: int, n_blocks: int) -> int:
        for _ in range(n_blocks):
            length = (length + 1) // 2
        return length

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        # embeds: [B, L, H] -> [B, ceil(L/2^n), H]
        x = embeds.transpose(1, 2)  # [B, H, L]
        for block in self.blocks:
            x = block(x)
        return x.transpose(1, 2)


class BottleneckResidualConvBlock(nn.Module):
    """Variante bottleneck (hidden -> mid -> hidden) pour réduire le coût."""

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
            channels, mid_channels, kernel_size, stride=1, padding=kernel_size // 2,
            bias=False, dtype=dtype, device=device,
        )
        self.norm1 = nn.GroupNorm(norm_groups, mid_channels, dtype=dtype, device=device)
        self.conv2 = nn.Conv1d(
            mid_channels, channels, 3, stride=2, padding=1,
            bias=False, dtype=dtype, device=device,
        )
        self.norm2 = nn.GroupNorm(norm_groups, channels, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2:
            x = F.pad(x, (0, 1))
        out = self.conv2(F.gelu(self.norm1(self.conv1(x))))
        out = self.norm2(out)
        skip = F.adaptive_avg_pool1d(x, out.shape[-1])
        return F.gelu(out + skip)


class Projector(nn.Module):
    """RMSNorm -> Linear -> SiLU -> Linear, avec skip résiduel si dims égales.

    Le second Linear est initialisé à zéro : avec le skip, le projecteur démarre
    à l'identité (préfixe compressé non nul), ce qui stabilise le warm-up.
    """

    def __init__(
        self,
        in_dim: int = 5120,
        out_dim: int | None = None,
        mid_dim: int | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        out_dim = out_dim or in_dim
        mid_dim = mid_dim or out_dim
        self.norm = nn.RMSNorm(in_dim, dtype=dtype, device=device)
        self.l1 = nn.Linear(in_dim, mid_dim, bias=False, dtype=dtype, device=device)
        self.l2 = nn.Linear(mid_dim, out_dim, bias=False, dtype=dtype, device=device)
        nn.init.zeros_(self.l2.weight)
        self.residual = in_dim == out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.l2(F.silu(self.l1(self.norm(x))))
        return x + y if self.residual else y


class HierarchicalCompressor(nn.Module):
    """Encodeur + projecteur + séparateur appris (optionnel).

    forward: [B, L, H] -> [B, ceil(L/2^n) (+1 si séparateur), H]
    """

    def __init__(
        self,
        hidden: int = 5120,
        n_blocks: int = 3,
        kernel_size: int = 5,
        mid_channels: int | None = None,
        use_separator: bool = True,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.encoder = HierarchicalEncoder(
            hidden, n_blocks, kernel_size, mid_channels, dtype=dtype, device=device
        )
        self.projector = Projector(hidden, hidden, dtype=dtype, device=device)
        self.use_separator = use_separator
        if use_separator:
            self.separator = nn.Parameter(torch.zeros(hidden, dtype=dtype, device=device))

    def output_length(self, length: int) -> int:
        n = HierarchicalEncoder.output_length(length, self.n_blocks)
        return n + (1 if self.use_separator else 0)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        out = self.projector(self.encoder(embeds))
        if self.use_separator:
            sep = self.separator.unsqueeze(0).unsqueeze(0).expand(out.shape[0], 1, -1)
            out = torch.cat([out, sep], dim=1)
        return out

    @property
    def compression_ratio(self) -> float:
        return 2.0 ** self.n_blocks

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _selftest() -> None:
    torch.manual_seed(0)
    B, H = 2, 64
    for n_blocks, expected_div in [(2, 4), (3, 8), (4, 16)]:
        comp = HierarchicalCompressor(H, n_blocks=n_blocks, use_separator=True)
        for L in (2048, 1001):
            x = torch.randn(B, L, H)
            y = comp(x)
            exp = HierarchicalEncoder.output_length(L, n_blocks) + 1
            assert y.shape == (B, exp, H), (n_blocks, L, y.shape, exp)
            loss = y.float().pow(2).mean()
            loss.backward()
            assert comp.encoder.blocks[0].conv1.weight.grad is not None
            assert comp.projector.l2.weight.grad is not None
            comp.zero_grad()
        print(f"n_blocks={n_blocks}: OK (ratio {expected_div}x, out {exp})")
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
