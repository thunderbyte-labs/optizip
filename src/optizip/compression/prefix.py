"""The complete trainable prefix: encoder + optional projector + separator."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import HierarchicalEncoder
from .projector import Projector
from .spec import EncoderSpec, PrefixSpec, ProjectorSpec


class HierarchicalPrefix(nn.Module):
    """Encode, project, and append a separator to a sequence of embeddings.

    forward: [B, L, H] -> [B, ceil(L / 2^n) (+1 if separator), H]
    """

    def __init__(
        self,
        hidden: int = 5120,
        n_blocks: int = 3,
        kernel_size: int = 5,
        mid_channels: int | None = None,
        norm_groups: int = 1,
        use_projector: bool = True,
        projector_mid: int | None = None,
        use_separator: bool = True,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.use_separator = use_separator
        self.use_projector = use_projector
        self.encoder = HierarchicalEncoder(
            hidden,
            n_blocks=n_blocks,
            kernel_size=kernel_size,
            mid_channels=mid_channels,
            norm_groups=norm_groups,
            dtype=dtype,
            device=device,
        )
        self.projector = (
            Projector(
                hidden,
                hidden,
                mid_dim=projector_mid,
                dtype=dtype,
                device=device,
            )
            if use_projector
            else None
        )
        if use_separator:
            self.separator = nn.Parameter(torch.zeros(hidden, dtype=dtype, device=device))

    @classmethod
    def from_spec(
        cls,
        spec: PrefixSpec,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> "HierarchicalPrefix":
        encoder = spec.encoder
        projector = spec.projector
        return cls(
            hidden=encoder.hidden,
            n_blocks=encoder.n_blocks,
            kernel_size=encoder.kernel_size,
            mid_channels=encoder.mid_channels,
            norm_groups=encoder.norm_groups,
            use_projector=projector is not None,
            projector_mid=projector.mid_dim if projector is not None else None,
            use_separator=spec.use_separator,
            dtype=dtype,
            device=device,
        )

    @property
    def spec(self) -> PrefixSpec:
        return PrefixSpec.from_prefix(self)

    def output_length(self, length: int) -> int:
        compressed = HierarchicalEncoder.output_length(length, self.n_blocks)
        return compressed + (1 if self.use_separator else 0)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        out = self.encoder(embeds)
        if self.projector is not None:
            out = self.projector(out)
        if self.use_separator:
            separator = self.separator.unsqueeze(0).unsqueeze(0).expand(
                out.shape[0], 1, -1
            )
            out = torch.cat([out, separator], dim=1)
        return out

    @property
    def compression_ratio(self) -> float:
        return 2.0**self.n_blocks

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Backward-compatible name used by the pre-refactor Stage A code.
HierarchicalCompressor = HierarchicalPrefix


def _selftest() -> None:
    torch.manual_seed(0)
    B, H = 2, 64
    for n_blocks, expected_div in [(2, 4), (3, 8), (4, 16)]:
        prefix = HierarchicalPrefix(H, n_blocks=n_blocks, use_separator=True)
        for length in (2048, 1001):
            x = torch.randn(B, length, H)
            y = prefix(x)
            expected = HierarchicalEncoder.output_length(length, n_blocks) + 1
            assert y.shape == (B, expected, H), (n_blocks, length, y.shape, expected)
            loss = y.float().pow(2).mean()
            loss.backward()
            assert prefix.encoder.blocks[0].conv1.weight.grad is not None
            assert prefix.projector is not None
            assert prefix.projector.l2.weight.grad is not None
            prefix.zero_grad()
        print(f"n_blocks={n_blocks}: OK (ratio {expected_div}x, out {expected})")
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
