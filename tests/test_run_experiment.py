"""Tests for the unified runner, presets and checkpoint compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from optizip.presets import capacity_recon, prefix_lora, prefix_only
from optizip.run import run_experiment
from optizip.train import Phase, RunConfig

from tests.golden.cases import CharTokenizer, FIXTURE, MockBackbone


def _run(tmp_path: Path, **overrides):
    kwargs = dict(
        variant="prefix_only",
        run_name="test",
        output_dir=str(tmp_path / "run"),
        model="unused",
        backbone_factory=lambda: MockBackbone(97, 16),
        tokenizer_factory=CharTokenizer,
        n_blocks=2,
        mid_channels=8,
        context_tokens=8,
        continuation_tokens=4,
        train_data=str(FIXTURE),
        val_data=str(FIXTURE),
        batch_size=2,
        grad_accum=1,
        eval_batch_size=2,
        eval_batches=1,
        eval_max_batches=1,
        eval_every=1,
        save_every=2,
        log_every=0,
        seed=0,
        phases=(Phase(name="lm", objective="continuation", max_steps=2),),
    )
    kwargs.update(overrides)
    return run_experiment(**kwargs)


def test_prefix_only_smoke(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.checkpoint is not None and result.checkpoint.exists()
    assert (result.run_dir / "compressor_final.pt").exists()
    assert (result.run_dir / "manifest.json").exists()
    assert (result.run_dir / "eval.json").exists()
    assert result.eval is not None and "compressor" in result.eval
    assert result.manifest["variant"] == "prefix_only"
    assert len(result.metrics["phases"]) == 1

    payload = torch.load(result.checkpoint, map_location="cpu", weights_only=False)
    assert payload["kind"] == "optizip.checkpoint"
    assert payload["spec"]["encoder"]["n_blocks"] == 2
    assert "prefix" in payload["components"]


def test_bundle_and_legacy_checkpoints_can_initialize(tmp_path: Path) -> None:
    first = _run(tmp_path / "first")

    bundle_eval = _run(
        tmp_path / "bundle_eval",
        mode="eval",
        init_from=str(first.checkpoint),
        phases=(Phase(name="lm", objective="continuation", max_steps=1),),
    )
    assert bundle_eval.eval is not None

    legacy_eval = _run(
        tmp_path / "legacy_eval",
        mode="eval",
        init_from=str(first.run_dir / "compressor_final.pt"),
        phases=(Phase(name="lm", objective="continuation", max_steps=1),),
    )
    assert legacy_eval.eval is not None


def test_capacity_recon_has_two_phases(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        variant="capacity_recon",
        phases=(
            Phase(name="recon", objective="reconstruction", max_steps=1),
            Phase(name="lm", objective="continuation", max_steps=1),
        ),
    )
    assert len(result.metrics["phases"]) == 2
    assert (result.run_dir / "phase_00_recon.pt").exists()
    assert (result.run_dir / "phase_01_lm.pt").exists()


def test_dry_run_writes_manifest_without_checkpoint(tmp_path: Path) -> None:
    result = _run(tmp_path, dry_run=True)
    assert result.checkpoint is None
    assert result.eval is None
    assert (result.run_dir / "manifest.json").exists()


def test_history_is_recorded(tmp_path: Path) -> None:
    result = _run(tmp_path, eval_every=1, log_every=1)
    history = result.metrics["phases"][0]["history"]
    assert any("eval" in record for record in history)
    assert any("train_loss" in record for record in history)
    metrics_path = result.run_dir / "metrics.jsonl"
    assert metrics_path.exists()
    lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(history)


def test_lora_is_explicitly_not_implemented(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="LoRA"):
        _run(tmp_path, lora=True)


def test_resume_extends_steps(tmp_path: Path) -> None:
    first = _run(
        tmp_path / "first",
        save_optimizer=True,
        phases=(Phase(name="lm", objective="continuation", max_steps=2),),
    )
    resumed = _run(
        tmp_path / "resumed",
        resume_from=str(first.checkpoint),
        mode="train",
        phases=(Phase(name="lm", objective="continuation", max_steps=4),),
    )
    assert resumed.metrics["phases"][0]["steps"] == 4
    assert resumed.checkpoint is not None and resumed.checkpoint.exists()


def test_presets() -> None:
    assert prefix_only().variant == "prefix_only"
    assert prefix_only().n_blocks == 3
    assert prefix_lora().lora is True
    assert prefix_lora().variant == "prefix_lora"
    cap = capacity_recon()
    assert cap.variant == "capacity_recon"
    assert cap.mid_channels == 2048
    assert [phase.name for phase in cap.phases] == ["recon", "lm"]


def test_config_manifest_roundtrip() -> None:
    config = prefix_only()
    restored = RunConfig(**config.to_manifest())
    assert restored.phases == config.phases
    assert restored.eval_modes == config.eval_modes
    assert restored.betas == config.betas
    assert restored.init_components == config.init_components


@pytest.mark.parametrize(
    ("name", "variant"),
    [
        ("prefix_only", "prefix_only"),
        ("prefix_lora", "prefix_lora"),
        ("capacity_recon", "capacity_recon"),
        ("prefix_only_mid2048", "prefix_only"),
        ("prefix_only_mid2048_2000", "prefix_only"),
        ("prefix_only_mid5120", "prefix_only"),
    ],
)
def test_config_files_load(name: str, variant: str) -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "03_qwen38_hierarchical"
        / "configs"
        / f"{name}.json"
    )
    config = RunConfig(**json.loads(path.read_text(encoding="utf-8")))
    assert config.variant == variant
    assert config.phases
