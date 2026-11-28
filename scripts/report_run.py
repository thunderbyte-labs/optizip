#!/usr/bin/env python3
"""Summarize an optizip run: intermediate evals, final PPL, checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="directory containing metrics.jsonl / manifest.json")
    parser.add_argument("--compare", default=None, help="reference eval JSON to diff")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    records = _load_jsonl(run_dir / "metrics.jsonl")
    evals = [record for record in records if "eval" in record]
    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    final_path = run_dir / "eval.json"
    final = (
        json.loads(final_path.read_text(encoding="utf-8"))
        if final_path.exists()
        else None
    )

    if args.json:
        payload = {
            "run_dir": str(run_dir),
            "variant": manifest.get("variant") if manifest else None,
            "mid_channels": manifest["config"]["mid_channels"] if manifest else None,
            "intermediate": evals,
            "final": final,
            "checkpoints": sorted(path.name for path in run_dir.glob("*.pt")),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"run      : {run_dir}")
    if manifest:
        print(
            f"variante : {manifest.get('variant')} | "
            f"mid_channels={manifest['config'].get('mid_channels')} | "
            f"steps={sum(p.get('steps', 0) for p in manifest.get('metrics', []))}"
        )
    if not evals:
        print("aucun résultat intermédiaire pour le moment")
        return 0

    modes = ["compressor", "truncation", "meanpool", "full"]
    print()
    print("step | " + " | ".join(f"{mode:>12}" for mode in modes) + " | tokens")
    print("-----+" + "+".join("-" * 14 for _ in modes) + "+-------")
    for record in evals:
        step = record["step"]
        values = record["eval"]
        tokens = next(
            (values[mode]["n_tokens"] for mode in modes if mode in values), 0
        )
        row = " | ".join(
            _fmt(values[mode]["ppl"] if mode in values else None) for mode in modes
        )
        print(f"{step:>4} | {row} | {tokens:>6}")

    if final:
        print()
        print("final (50 batches) :")
        for mode in modes:
            if mode in final:
                print(f"  {mode:>12}: PPL {_fmt(final[mode]['ppl'])}")

    if args.compare:
        reference = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        reference = reference.get("results", reference)
        print()
        print(f"comparaison à {args.compare} :")
        target = final or (evals[-1]["eval"] if evals else None)
        if target:
            for mode in modes:
                if mode in reference and mode in target:
                    delta = target[mode]["ppl"] - reference[mode]["ppl"]
                    print(
                        f"  {mode:>12}: {_fmt(target[mode]['ppl'])} "
                        f"vs {_fmt(reference[mode]['ppl'])} (Δ {delta:+.3f})"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
