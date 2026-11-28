"""Configuration partagée prefix_only (ex-Stage A)."""

from __future__ import annotations

import argparse

from wrapper import DEFAULT_MODEL


def build_argparser(prog: str = "prefix_only") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog)
    # Modèle
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--n-blocks", type=int, default=3, help="2=4x, 3=8x, 4=16x")
    p.add_argument("--mid-channels", type=int, default=None,
                   help="encodeur bottleneck si != hidden (None = fidèle)")
    p.add_argument("--no-separator", action="store_true")
    p.add_argument("--keep-compressed", action="store_true",
                   help="ne pas déquantifier (échoue sans kernels vLLM)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    # Données
    p.add_argument("--data", default="/shared/articles_part_a.jsonl")
    p.add_argument("--val-data", default=None)
    p.add_argument("--context-tokens", type=int, default=2048)
    p.add_argument("--continuation-tokens", type=int, default=256)
    p.add_argument("--take", type=int, default=None, help="nb max de documents")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--shuffle-buffer", type=int, default=1000)
    # Entraînement
    p.add_argument("--output-dir", default="experiments/03_qwen38_hierarchical/prefix_only/outputs/run")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--overfit-batches", type=int, default=0,
                   help="répéter les N premiers batches (test de pipeline)")
    return p
