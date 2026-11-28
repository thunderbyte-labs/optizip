"""Parsing and comparison helpers for run reports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_STEP_RE = re.compile(r"step (\d+)/\d+")
_TRAIN_RE = re.compile(
    r"step (\d+)/\d+ \| loss ([\d.]+) \| ppl ([\d.]+) \| "
    r"lr ([\d.eE+-]+) \| ([\d.]+) step/s"
)
_VAL_RE = re.compile(r"val loss ([\d.]+) \| ppl ([\d.]+)")


def parse_legacy_train_log(path: str | Path) -> dict[int, float]:
    """Extract ``{step: val_ppl}`` from the pre-refactor train.log format."""
    values: dict[int, float] = {}
    current_step: int | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        step_match = _STEP_RE.search(line)
        if step_match:
            current_step = int(step_match.group(1))
        val_match = _VAL_RE.search(line)
        if val_match and current_step is not None:
            values[current_step] = float(val_match.group(2))
    return values


def legacy_history(
    path: str | Path,
    *,
    continuation_tokens: int = 128,
    eval_batches: int = 8,
) -> list[dict[str, Any]]:
    """Convert a pre-refactor ``train.log`` into ``metrics.jsonl`` records."""
    records: list[dict[str, Any]] = []
    current_step: int | None = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        train_match = _TRAIN_RE.search(line)
        if train_match:
            current_step = int(train_match.group(1))
            records.append(
                {
                    "step": current_step,
                    "train_loss": float(train_match.group(2)),
                    "train_ppl": float(train_match.group(3)),
                    "lr": float(train_match.group(4)),
                    "step_per_s": float(train_match.group(5)),
                    "source": "legacy_train_log",
                }
            )
            continue

        val_match = _VAL_RE.search(line)
        if val_match and current_step is not None:
            records.append(
                {
                    "step": current_step,
                    "eval": {
                        "compressor": {
                            "mean_nll": float(val_match.group(1)),
                            "ppl": float(val_match.group(2)),
                            "n_tokens": eval_batches * continuation_tokens,
                        }
                    },
                    "source": "legacy_train_log",
                }
            )
    return records


def load_metrics_history(path: str | Path) -> list[dict[str, Any]]:
    """Load a ``metrics.jsonl`` file (empty list if missing)."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def compressor_ppl_by_step(records: list[dict[str, Any]]) -> dict[int, float]:
    """Extract ``{step: compressor PPL}`` from ``metrics.jsonl`` records."""
    values: dict[int, float] = {}
    for record in records:
        evaluation = record.get("eval")
        if evaluation and "compressor" in evaluation:
            values[int(record["step"])] = float(evaluation["compressor"]["ppl"])
    return values


def compare_ppl(
    baseline: dict[int, float],
    candidate: dict[int, float],
) -> list[dict[str, float | int | None]]:
    """Return one row per step present in either run."""
    rows = compare_many({"baseline": baseline, "candidate": candidate})
    for row in rows:
        left = row["baseline"]
        right = row["candidate"]
        row["delta"] = None if left is None or right is None else right - left
    return rows


def compare_many(
    series: dict[str, dict[int, float]],
) -> list[dict[str, float | int | None]]:
    """Return one row per step, with one column per named series."""
    steps: set[int] = set()
    for values in series.values():
        steps.update(values)
    rows: list[dict[str, float | int | None]] = []
    for step in sorted(steps):
        row: dict[str, float | int | None] = {"step": step}
        for label, values in series.items():
            row[label] = values.get(step)
        rows.append(row)
    return rows


def load_ppl_series(path: str | Path) -> dict[int, float]:
    """Load PPL by step from either a legacy ``train.log`` or ``metrics.jsonl``."""
    path = Path(path)
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            return compressor_ppl_by_step(load_metrics_history(path))
        return parse_legacy_train_log(path)
    return {}

