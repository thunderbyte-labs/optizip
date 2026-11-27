#!/usr/bin/env python3
"""Stage A — évaluation PPL de continuation + baselines.

Modes :
  compressor : préfixe compressé par l'encodeur hiérarchique entraîné
  truncation : on garde les derniers `target_len` tokens du contexte
  meanpool   : moyenne adaptative du contexte vers `target_len` tokens
  full       : contexte complet (borne supérieure, pas de compression)
  all        : les quatre modes en une seule passe (un seul chargement du modèle)

Exemple :
  python stage_a/eval.py --model <snapshot> --data <val.jsonl> --mode all \
      --n-blocks 3 --mid-channels 1024 --checkpoint stage_a/outputs/lm_8x_short/compressor_final.pt \
      --context-tokens 1024 --continuation-tokens 128 --max-batches 20 \
      --output stage_a/outputs/eval_all.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data import JsonlTextDataset, collate
from wrapper import QwenHierarchicalLM, load_backbone

ALL_MODES = ["compressor", "truncation", "meanpool", "full"]


def build_prefix(model, ctx: torch.Tensor, mode: str, target_len: int) -> torch.Tensor:
    if mode == "compressor":
        return model.compressor(model.embed_tokens(ctx))
    if mode == "truncation":
        return model.embed_tokens(ctx[:, -target_len:])
    if mode == "meanpool":
        emb = model.embed_tokens(ctx).transpose(1, 2)
        emb = F.adaptive_avg_pool1d(emb.float(), target_len).to(emb.dtype)
        return emb.transpose(1, 2)
    if mode == "full":
        return model.embed_tokens(ctx)
    raise ValueError(mode)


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

    backbone = load_backbone(args.model, dtype=dtype,
                             dequantize=not args.keep_compressed)
    model = QwenHierarchicalLM(
        backbone, n_blocks=args.n_blocks, mid_channels=args.mid_channels,
        use_separator=True,
    )
    if args.checkpoint:
        model.load_compressor_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        print(f"[eval] checkpoint chargé: {args.checkpoint}")
    model.eval()

    ds = JsonlTextDataset(
        args.data, tok,
        context_tokens=args.context_tokens,
        continuation_tokens=args.continuation_tokens,
        shuffle_buffer=0, seed=0,
        take=args.take or args.max_batches * args.batch_size,
    )
    loader = DataLoader(ds, batch_size=args.batch_size,
                        collate_fn=lambda b: collate(b, pad_id))

    target_len = model.compressor.output_length(args.context_tokens)
    stats = {m: {"nll": 0.0, "tokens": 0} for m in modes}
    t0 = time.time()

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.max_batches:
                break
            ctx = batch["context_ids"].to(backbone.device)
            cont = batch["continuation_ids"].to(backbone.device)
            for mode in modes:
                prefix = build_prefix(model, ctx, mode, target_len)
                loss, labels = model.loss_from_prefix(prefix, cont)
                n_tok = (labels[:, 1:] != -100).sum().item()
                stats[mode]["nll"] += loss.item() * n_tok
                stats[mode]["tokens"] += n_tok

    results = {}
    for mode in modes:
        mean_nll = stats[mode]["nll"] / max(1, stats[mode]["tokens"])
        results[mode] = {
            "mean_nll": mean_nll,
            "ppl": math.exp(mean_nll),
            "n_tokens": stats[mode]["tokens"],
        }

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
