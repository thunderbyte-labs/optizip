"""Tests for report parsing and comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from optizip.report import (
    compare_many,
    compare_ppl,
    compressor_ppl_by_step,
    legacy_history,
    load_metrics_history,
    load_ppl_series,
    parse_legacy_train_log,
)


def test_parse_legacy_train_log(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "\n".join(
            [
                "2026-01-01 | step 100/1000 | loss 2.0 | ppl 7.5 | lr 1.00e-04 | 0.10 step/s",
                "2026-01-01 |   val loss 2.05 | ppl 7.77",
                "2026-01-01 | step 200/1000 | loss 2.1 | ppl 8.0 | lr 9.00e-05 | 0.10 step/s",
                "2026-01-01 |   val loss 2.02 | ppl 7.54",
            ]
        ),
        encoding="utf-8",
    )
    assert parse_legacy_train_log(log) == {100: 7.77, 200: 7.54}

    records = legacy_history(log, continuation_tokens=128, eval_batches=8)
    assert [record["step"] for record in records] == [100, 100, 200, 200]
    assert records[0]["train_loss"] == 2.0
    assert records[1]["eval"]["compressor"]["ppl"] == 7.77
    assert records[1]["eval"]["compressor"]["n_tokens"] == 1024


def test_compare_ppl(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "step": 100,
                        "eval": {
                            "compressor": {"ppl": 7.9},
                            "truncation": {"ppl": 4.5},
                        },
                    }
                ),
                json.dumps(
                    {
                        "step": 200,
                        "eval": {"compressor": {"ppl": 7.7}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    candidate = compressor_ppl_by_step(load_metrics_history(metrics))
    assert candidate == {100: 7.9, 200: 7.7}

    rows = compare_ppl({100: 8.0}, candidate)
    assert rows[0]["step"] == 100
    assert rows[0]["baseline"] == 8.0
    assert rows[0]["candidate"] == 7.9
    assert rows[0]["delta"] == pytest.approx(-0.1)
    assert rows[1]["delta"] is None


def test_load_ppl_series_and_compare_many(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "2026-01-01 | step 100/1000 | loss 2.0 | ppl 7.5 | lr 1e-4 | 0.1 step/s\n"
        "2026-01-01 |   val loss 2.05 | ppl 7.77\n",
        encoding="utf-8",
    )
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        json.dumps({"step": 100, "eval": {"compressor": {"ppl": 7.9}}}) + "\n"
        + json.dumps({"step": 200, "eval": {"compressor": {"ppl": 7.5}}}) + "\n",
        encoding="utf-8",
    )
    series = {
        "a": load_ppl_series(log),
        "b": load_ppl_series(metrics),
        "missing": load_ppl_series(tmp_path / "nope.jsonl"),
    }
    assert series["a"] == {100: 7.77}
    assert series["b"] == {100: 7.9, 200: 7.5}
    assert series["missing"] == {}

    rows = compare_many(series)
    assert rows == [
        {"step": 100, "a": 7.77, "b": 7.9, "missing": None},
        {"step": 200, "a": None, "b": 7.5, "missing": None},
    ]
