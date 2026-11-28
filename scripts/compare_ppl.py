#!/usr/bin/env python3
"""Compare intermediate PPL across any number of runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from optizip.report import (
    compare_many,
    compressor_ppl_by_step,
    load_metrics_history,
    load_ppl_series,
    parse_legacy_train_log,
)


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _parse_columns(items: list[str]) -> dict[str, dict[int, float]]:
    series: dict[str, dict[int, float]] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--column must be LABEL=PATH, got {item!r}")
        label, path = item.split("=", 1)
        series[label] = load_ppl_series(path)
    return series


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--column",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="repeatable: add a PPL column from train.log or metrics.jsonl",
    )
    parser.add_argument("--legacy-log", help="pre-refactor train.log")
    parser.add_argument("--metrics", help="new run metrics.jsonl")
    parser.add_argument("--baseline-label", default="1024")
    parser.add_argument("--candidate-label", default="2048")
    parser.add_argument("--delta-from", default=None, help="add delta columns vs this label")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.column:
        series = _parse_columns(args.column)
    else:
        if not args.legacy_log or not args.metrics:
            parser.error("provide --column, or both --legacy-log and --metrics")
        series = {
            args.baseline_label: parse_legacy_train_log(args.legacy_log),
            args.candidate_label: compressor_ppl_by_step(
                load_metrics_history(args.metrics)
            ),
        }

    labels = list(series)
    rows = compare_many(series)

    if args.delta_from:
        if args.delta_from not in series:
            raise SystemExit(f"unknown --delta-from label: {args.delta_from!r}")
        for row in rows:
            base = row[args.delta_from]
            for label in labels:
                if label == args.delta_from:
                    continue
                value = row[label]
                row[f"delta:{label}"] = (
                    None if base is None or value is None else value - base
                )

    if args.json:
        print(json.dumps({"labels": labels, "rows": rows}, indent=2))
        return 0

    headers = ["step"] + labels
    if args.delta_from:
        headers += [f"d {label}" for label in labels if label != args.delta_from]
    widths = [max(5, len(header)) for header in headers]
    print(" | ".join(header.rjust(width) for header, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        cells = [str(row["step"])]
        for label in labels:
            cells.append(_fmt(row[label]))
        if args.delta_from:
            for label in labels:
                if label == args.delta_from:
                    continue
                delta = row[f"delta:{label}"]
                cells.append("—" if delta is None else f"{delta:+.3f}")
        print(
            " | ".join(cell.rjust(width) for cell, width in zip(cells, widths))
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
