"""Serializable architecture specifications for the hierarchical prefix."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EncoderSpec:
    hidden: int
    n_blocks: int = 3
    kernel_size: int = 5
    mid_channels: int | None = None
    norm_groups: int = 1

    def __post_init__(self) -> None:
        if self.hidden < 1:
            raise ValueError("hidden must be >= 1")
        if self.n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd and >= 1, got {self.kernel_size}")
        if self.mid_channels is not None and self.mid_channels < 1:
            raise ValueError("mid_channels must be >= 1 when provided")
        if self.norm_groups < 1:
            raise ValueError("norm_groups must be >= 1")

    @property
    def effective_mid_channels(self) -> int:
        return self.mid_channels or self.hidden

    @property
    def compression_ratio(self) -> float:
        return float(2**self.n_blocks)

    def output_length(self, length: int) -> int:
        for _ in range(self.n_blocks):
            length = (length + 1) // 2
        return length


@dataclass(frozen=True)
class ProjectorSpec:
    in_dim: int
    out_dim: int | None = None
    mid_dim: int | None = None
    zero_init: bool = True
    residual: bool | None = None

    def __post_init__(self) -> None:
        if self.in_dim < 1:
            raise ValueError("in_dim must be >= 1")
        if self.out_dim is not None and self.out_dim < 1:
            raise ValueError("out_dim must be >= 1 when provided")
        if self.mid_dim is not None and self.mid_dim < 1:
            raise ValueError("mid_dim must be >= 1 when provided")

    @property
    def effective_out_dim(self) -> int:
        return self.out_dim or self.in_dim

    @property
    def effective_residual(self) -> bool:
        if self.residual is None:
            return self.in_dim == self.effective_out_dim
        return self.residual


@dataclass(frozen=True)
class PrefixSpec:
    """Architecture of the trainable prefix.

    A prefix is an encoder (length compression), an optional projector
    (representation alignment), and an optional learned separator token.
    """

    encoder: EncoderSpec
    projector: ProjectorSpec | None = None
    use_separator: bool = True
    format_version: int = 1

    def output_length(self, length: int) -> int:
        compressed = self.encoder.output_length(length)
        return compressed + (1 if self.use_separator else 0)

    @property
    def compression_ratio(self) -> float:
        return self.encoder.compression_ratio

    @classmethod
    def from_prefix(cls, prefix) -> "PrefixSpec":
        encoder = prefix.encoder
        projector = prefix.projector
        return cls(
            encoder=EncoderSpec(
                hidden=encoder.hidden,
                n_blocks=encoder.n_blocks,
                kernel_size=encoder.kernel_size,
                mid_channels=(
                    None
                    if encoder.mid_channels == encoder.hidden
                    else encoder.mid_channels
                ),
                norm_groups=encoder.norm_groups,
            ),
            projector=(
                None
                if projector is None
                else ProjectorSpec(
                    in_dim=projector.in_dim,
                    out_dim=projector.out_dim,
                    mid_dim=(
                        None
                        if projector.mid_dim == projector.out_dim
                        else projector.mid_dim
                    ),
                    zero_init=projector.zero_init,
                    residual=projector.residual,
                )
            ),
            use_separator=prefix.use_separator,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PrefixSpec":
        encoder = data["encoder"]
        projector = data.get("projector")
        return cls(
            encoder=EncoderSpec(**encoder),
            projector=ProjectorSpec(**projector) if projector is not None else None,
            use_separator=bool(data.get("use_separator", True)),
            format_version=int(data.get("format_version", 1)),
        )
