"""Parsing and comparison helpers for run reports."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_STEP_RE = re.compile(r"step (\d+)/\d+")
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
    rows: list[dict[str, float | int | None]] = []
    for step in sorted(set(baseline) | set(candidate)):
        left = baseline.get(step)
        right = candidate.get(step)
        rows.append(
            {
                "step": step,
                "baseline": left,
                "candidate": right,
                "delta": None if left is None or right is None else right - left,
            }
        )
    return rows
