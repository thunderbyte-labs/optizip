#!/usr/bin/env python3
"""Backfill a ``metrics.jsonl`` file from a pre-refactor ``train.log``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from optizip.report import legacy_history


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--continuation-tokens", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=8)
    args = parser.parse_args()

    records = legacy_history(
        args.log,
        continuation_tokens=args.continuation_tokens,
        eval_batches=args.eval_batches,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    n_train = sum(1 for record in records if "train_loss" in record)
    n_eval = sum(1 for record in records if "eval" in record)
    print(f"wrote {len(records)} records ({n_train} train, {n_eval} eval) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
