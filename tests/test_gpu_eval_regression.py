"""Real-model regression: the unified runner must reproduce the historical PPL.

Marked ``gpu`` and ``slow``.  Run with ``make test-gpu``; it loads the 27B
backbone (~3 min) and evaluates 50 batches (~3 min).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from optizip.models import DEFAULT_MODEL
from optizip.presets import prefix_only
from optizip.run import run

PREFIX_DIR = Path(__file__).resolve().parents[1] / (
    "experiments/03_qwen38_hierarchical/prefix_only"
)
CHECKPOINT = PREFIX_DIR / "outputs/lm_8x_run1/compressor_final.pt"
REFERENCE = PREFIX_DIR / "outputs/eval_run1.json"
VAL_DATA = Path("/shared/articles_part_b.jsonl")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(
        not (Path(DEFAULT_MODEL).exists() and CHECKPOINT.exists() and VAL_DATA.exists()),
        reason="Qwen checkpoint, historical compressor checkpoint or validation data missing",
    ),
]


def test_unified_eval_matches_historical_run(tmp_path: Path) -> None:
    config = replace(
        prefix_only(),
        mode="eval",
        init_from=str(CHECKPOINT),
        seed=0,
        take=50,
        batch_size=1,
        eval_batch_size=1,
        eval_max_batches=50,
        train_data=str(VAL_DATA),
        val_data=str(VAL_DATA),
        gradient_checkpointing=False,
        output_dir=str(tmp_path),
    )
    result = run(config)
    assert result.eval is not None

    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))["results"]
    for mode, reference in expected.items():
        actual = result.eval[mode]
        assert actual["n_tokens"] == reference["n_tokens"], mode
        assert actual["mean_nll"] == pytest.approx(
            reference["mean_nll"], rel=0, abs=1e-9
        ), mode
        assert actual["ppl"] == pytest.approx(
            reference["ppl"], rel=1e-9
        ), mode
