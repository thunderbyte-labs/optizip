#!/usr/bin/env python3
"""Compare intermediate PPL between a legacy train.log and a new run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from optizip.report import (
    compare_ppl,
    compressor_ppl_by_step,
    load_metrics_history,
    parse_legacy_train_log,
)


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-log", required=True, help="pre-refactor train.log")
    parser.add_argument("--metrics", required=True, help="new run metrics.jsonl")
    parser.add_argument("--baseline-label", default="1024")
    parser.add_argument("--candidate-label", default="2048")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    baseline = parse_legacy_train_log(args.legacy_log)
    candidate = compressor_ppl_by_step(load_metrics_history(args.metrics))
    rows = compare_ppl(baseline, candidate)

    if args.json:
        print(
            json.dumps(
                {
                    "baseline_label": args.baseline_label,
                    "candidate_label": args.candidate_label,
                    "rows": rows,
                },
                indent=2,
            )
        )
        return 0

    print(
        f"{'step':>5} | {args.baseline_label:>8} | {args.candidate_label:>8} | delta"
    )
    print("------+" + "-" * 10 + "+" + "-" * 10 + "+" + "-" * 8)
    for row in rows:
        delta = "—" if row["delta"] is None else f"{row['delta']:+.3f}"
        print(
            f"{row['step']:>5} | {_fmt(row['baseline']):>8} | "
            f"{_fmt(row['candidate']):>8} | {delta:>8}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
