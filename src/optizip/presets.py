"""A/B/C are just presets of the same RunConfig."""

from __future__ import annotations

from dataclasses import replace

from optizip.models import DEFAULT_MODEL
from optizip.train.recipe import Phase, RunConfig


def base_config() -> RunConfig:
    """Defaults matching the original Stage A 8x run."""
    return RunConfig(
        family="qwen38_hierarchical",
        model=str(DEFAULT_MODEL),
        gradient_checkpointing=True,
        n_blocks=3,
        kernel_size=5,
        mid_channels=1024,
        use_projector=True,
        use_separator=True,
        context_tokens=1024,
        continuation_tokens=128,
        train_data="/shared/articles_part_a.jsonl",
        val_data="/shared/articles_part_b.jsonl",
        take=20000,
        batch_size=1,
        grad_accum=4,
        lr_prefix=1e-4,
        weight_decay=0.01,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        eval_every=100,
        eval_batches=8,
        eval_max_batches=50,
        eval_batch_size=1,
        log_every=10,
        save_every=250,
        seed=42,
        phases=(Phase(name="lm", objective="continuation", max_steps=1000),),
    )


def prefix_only(**overrides) -> RunConfig:
    """Former Stage A: only the hierarchical prefix is trained, LM frozen."""
    return replace(
        base_config(),
        variant="prefix_only",
        run_name="lm_8x_run1",
        **overrides,
    )


def prefix_lora(**overrides) -> RunConfig:
    """Former Stage B: prefix + LoRA on the first backbone layers.

    ``init_from`` should point at a ``prefix_only`` checkpoint.  Qwen3.8 mixes
    linear and full attention, so the default targets cover both families.
    """
    return replace(
        base_config(),
        variant="prefix_lora",
        run_name="lora6_r16_run1",
        mid_channels=5120,
        lora=True,
        lora_layers=6,
        lora_rank=16,
        lora_alpha=32,
        lora_targets=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "out_proj",
        ),
        lr_prefix=1e-5,
        lr_lora=1e-4,
        phases=(Phase(name="lm", objective="continuation", max_steps=2000),),
        **overrides,
    )


def capacity_recon(**overrides) -> RunConfig:
    """Former Stage C: larger encoder + reconstruction warm-up, then LM."""
    return replace(
        base_config(),
        variant="capacity_recon",
        run_name="cap2048_recon_lm_run1",
        mid_channels=2048,
        phases=(
            Phase(name="recon", objective="reconstruction", max_steps=1000),
            Phase(name="lm", objective="continuation", max_steps=2000),
        ),
        **overrides,
    )
