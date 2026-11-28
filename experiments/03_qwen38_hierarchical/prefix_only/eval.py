#!/usr/bin/env python3
"""Stage A — continuation PPL evaluation + baselines.

Modes:
  compressor : prefix compressed by the trained hierarchical encoder
  truncation : keep the last `target_len` context tokens
  meanpool   : adaptive mean of the context to `target_len` tokens
  full       : full context (upper bound, no compression)
  all        : all four modes in a single pass (one model load)

Example:
  python experiments/03_qwen38_hierarchical/prefix_only/eval.py --model <snapshot> --data <val.jsonl> --mode all \
      --n-blocks 3 --mid-channels 1024 --checkpoint experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_short/compressor_final.pt \
      --context-tokens 1024 --continuation-tokens 128 --max-batches 20 \
      --output experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_all.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from optizip.data import JsonlTextDataset, collate
from optizip.eval import ALL_MODES, evaluate_prefix_modes
from optizip.models import QwenHierarchicalLM, load_backbone


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint", default=None, help="compressor_*.pt")
    ap.add_argument("--mode", default="all", choices=ALL_MODES + ["all"])
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--mid-channels", type=int, default=None)
    ap.add_argument("--context-tokens", type=int, default=1024)
    ap.add_argument("--continuation-tokens", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-batches", type=int, default=20)
    ap.add_argument("--take", type=int, default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--keep-compressed", action="store_true")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    modes = ALL_MODES if args.mode == "all" else [args.mode]
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pad_id = tok.pad_token_id or tok.eos_token_id

    backbone = load_backbone(
        args.model, dtype=dtype, dequantize=not args.keep_compressed
    )
    model = QwenHierarchicalLM(
        backbone,
        n_blocks=args.n_blocks,
        mid_channels=args.mid_channels,
        use_separator=True,
    )
    if args.checkpoint:
        model.load_compressor_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        print(f"[eval] checkpoint chargé: {args.checkpoint}")
    model.eval()

    ds = JsonlTextDataset(
        args.data,
        tok,
        context_tokens=args.context_tokens,
        continuation_tokens=args.continuation_tokens,
        shuffle_buffer=0,
        seed=0,
        take=args.take or args.max_batches * args.batch_size,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, collate_fn=lambda b: collate(b, pad_id)
    )

    target_len = model.compressor.output_length(args.context_tokens)
    t0 = time.time()
    results = evaluate_prefix_modes(
        model,
        loader,
        modes,
        target_len=target_len,
        max_batches=args.max_batches,
    )

    out = {
        "n_blocks": args.n_blocks,
        "mid_channels": args.mid_channels,
        "context_tokens": args.context_tokens,
        "target_tokens": target_len,
        "compression": args.context_tokens / max(1, target_len),
        "max_batches": args.max_batches,
        "seconds": time.time() - t0,
        "results": results,
    }
    print(json.dumps(out, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
