"""Declarative configuration for the unified experiment runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from optizip.models import DEFAULT_MODEL


@dataclass(frozen=True)
class Phase:
    """One training phase (A/B: one continuation phase; C: recon then LM)."""

    name: str = "train"
    objective: str = "continuation"
    reconstruction_target: str = "context"
    max_steps: int = 1000
    lr_prefix: float | None = None
    lr_lora: float | None = None
    train_prefix: bool = True
    train_lora: bool = True
    eval_every: int | None = None
    save_every: int | None = None
    init_from: str | None = None


@dataclass
class RunConfig:
    """All parameters of one experiment.  A/B/C are just presets of this."""

    # ── identity / lineage ───────────────────────────────────────────────
    family: str = "qwen38_hierarchical"
    variant: str = "prefix_only"
    run_name: str = "run1"
    seed: int = 42
    mode: str = "train_eval"  # train | eval | train_eval
    init_from: str | None = None
    init_components: tuple[str, ...] = ("prefix",)
    resume_from: str | None = None
    strict_spec: bool = True

    # ── backbone ─────────────────────────────────────────────────────────
    model: str = str(DEFAULT_MODEL)
    backbone_dtype: str = "bfloat16"
    dequantize: bool = True
    strip_quant_wrappers: bool = True
    device: str = "cuda:0"
    attn_implementation: str = "auto"
    trust_remote_code: bool = True
    gradient_checkpointing: bool = False
    compile: bool = False

    # ── prefix ───────────────────────────────────────────────────────────
    hidden: int | None = None
    n_blocks: int = 3
    kernel_size: int = 5
    mid_channels: int | None = None
    use_projector: bool = True
    projector_mid: int | None = None
    use_separator: bool = True
    prefix_dtype: str | None = None

    # ── adapters (LoRA; Stage B) ─────────────────────────────────────────
    lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_layers: int | tuple[int, ...] = 6
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_include_ffn: bool = False

    # ── objective / phases ───────────────────────────────────────────────
    phases: tuple[Phase, ...] = (Phase(),)

    # ── data ─────────────────────────────────────────────────────────────
    train_data: str = "/shared/articles_part_a.jsonl"
    val_data: str | None = "/shared/articles_part_b.jsonl"
    text_field: str | None = None
    context_tokens: int = 1024
    continuation_tokens: int = 128
    take: int | None = None
    eval_take: int | None = None
    shuffle_buffer: int = 1000
    num_workers: int = 0
    pin_memory: bool = False

    # ── optimisation ─────────────────────────────────────────────────────
    batch_size: int = 1
    grad_accum: int = 4
    lr_prefix: float = 1e-4
    lr_projector: float | None = None
    lr_separator: float | None = None
    lr_lora: float = 1e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    schedule: str = "cosine"
    optimizer: str = "adamw"
    reset_optimizer_per_phase: bool = True

    # ── evaluation ───────────────────────────────────────────────────────
    eval_modes: tuple[str, ...] = ("compressor", "truncation", "meanpool", "full")
    eval_every: int = 100
    eval_batches: int = 8
    eval_max_batches: int = 50
    eval_batch_size: int = 1
    save_per_sample_nll: bool = False
    bootstrap_samples: int = 0
    qualitative_samples: int = 0

    # ── runtime / logging ────────────────────────────────────────────────
    log_every: int = 10
    save_every: int = 250
    keep_last_n: int | None = None
    deterministic: bool = False
    overfit_batches: int = 0
    dry_run: bool = False
    use_wandb: bool = False
    wandb_project: str | None = None

    # ── outputs ──────────────────────────────────────────────────────────
    artifact_root: str = "/shared/optizip-shared/artifacts"
    output_dir: str | None = None
    save_optimizer: bool = True
    save_full_bundle: bool = True
    record_git_sha: bool = True

    # ── test hooks (not serialized) ──────────────────────────────────────
    backbone_factory: Callable[[], Any] | None = field(
        default=None, repr=False, compare=False
    )
    tokenizer_factory: Callable[[], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.phases = tuple(
            phase if isinstance(phase, Phase) else Phase(**phase) for phase in self.phases
        )
        self.init_components = tuple(self.init_components)
        self.lora_targets = tuple(self.lora_targets)
        self.eval_modes = tuple(self.eval_modes)
        self.betas = tuple(self.betas)
        if isinstance(self.lora_layers, list):
            self.lora_layers = tuple(self.lora_layers)

        if self.mode not in {"train", "eval", "train_eval"}:
            raise ValueError(f"mode must be train|eval|train_eval, got {self.mode!r}")
        if not self.phases:
            raise ValueError("phases must not be empty")
        for phase in self.phases:
            if phase.objective not in {"continuation", "reconstruction"}:
                raise ValueError(
                    f"phase {phase.name!r}: objective must be continuation|reconstruction"
                )
            if phase.reconstruction_target not in {"context", "embeddings"}:
                raise ValueError(
                    f"phase {phase.name!r}: reconstruction_target must be context|embeddings"
                )
            if phase.max_steps < 0:
                raise ValueError(f"phase {phase.name!r}: max_steps must be >= 0")
        if self.n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and >= 1")
        if self.context_tokens < 1 or self.continuation_tokens < 1:
            raise ValueError("context_tokens and continuation_tokens must be >= 1")
        if self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("batch_size and grad_accum must be >= 1")
        if self.schedule not in {"cosine", "linear", "constant"}:
            raise ValueError(f"unknown schedule: {self.schedule!r}")
        if self.optimizer not in {"adamw", "adafactor"}:
            raise ValueError(f"unknown optimizer: {self.optimizer!r}")

    def to_manifest(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class RunResult:
    run_dir: Path
    checkpoint: Path | None
    metrics: dict[str, Any]
    eval: dict[str, Any] | None
    manifest: dict[str, Any]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return None
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value
