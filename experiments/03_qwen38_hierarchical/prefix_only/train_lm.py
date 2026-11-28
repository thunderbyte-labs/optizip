#!/usr/bin/env python3
"""Stage A — entraînement de la CE de continuation contre Qwen3.8 gelé."""

from __future__ import annotations

import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from config import build_argparser
from data import JsonlTextDataset, collate
from wrapper import QwenHierarchicalLM, load_backbone


def main() -> int:
    args = build_argparser("train_lm").parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"args: {vars(args)}")
    dtype = getattr(torch, args.dtype)

    log("chargement du tokenizer…")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    pad_id = tok.pad_token_id or tok.eos_token_id

    log("chargement du backbone gelé…")
    t0 = time.time()
    backbone = load_backbone(
        args.model, dtype=dtype, dequantize=not args.keep_compressed
    )
    log(f"backbone chargé en {time.time() - t0:.1f} s")

    model = QwenHierarchicalLM(
        backbone,
        n_blocks=args.n_blocks,
        mid_channels=args.mid_channels,
        use_separator=not args.no_separator,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    n_train = model.n_trainable()
    log(f"paramètres entraînables (encodeur+projecteur): {n_train:,}")
    log(f"longueur compressée: {model.compressor.output_length(args.context_tokens)} "
        f"(ratio {model.compressor.compression_ratio:.1f}x)")

    ds = JsonlTextDataset(
        args.data,
        tok,
        context_tokens=args.context_tokens,
        continuation_tokens=args.continuation_tokens,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        take=args.take,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        collate_fn=lambda b: collate(b, pad_id),
        num_workers=args.num_workers,
    )

    val_loader = None
    if args.val_data:
        val_ds = JsonlTextDataset(
            args.val_data, tok,
            context_tokens=args.context_tokens,
            continuation_tokens=args.continuation_tokens,
            shuffle_buffer=0, seed=args.seed, take=args.eval_batches * args.batch_size,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size,
            collate_fn=lambda b: collate(b, pad_id), num_workers=0,
        )

    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.max_steps * args.warmup_ratio),
        num_training_steps=args.max_steps,
    )

    def evaluate() -> float | None:
        if val_loader is None:
            return None
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= args.eval_batches:
                    break
                loss, _ = model(batch["context_ids"], batch["continuation_ids"])
                total += loss.item()
                count += 1
        model.train()
        return total / max(1, count)

    model.train()
    step = 0
    micro = 0
    t_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    fixed_batches = None

    for epoch in itertools.count(1):
        for batch in loader:
            if args.overfit_batches:
                if fixed_batches is None:
                    fixed_batches = []
                if len(fixed_batches) < args.overfit_batches:
                    fixed_batches.append(batch)
                batch = fixed_batches[micro % len(fixed_batches)]

            loss, _ = model(batch["context_ids"], batch["continuation_ids"])
            (loss / args.grad_accum).backward()
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0:
                    elapsed = time.time() - t_start
                    log(
                        f"step {step}/{args.max_steps} | loss {loss.item():.4f} "
                        f"| ppl {math.exp(min(loss.item(), 20)):.2f} "
                        f"| lr {scheduler.get_last_lr()[0]:.2e} "
                        f"| {step / max(elapsed, 1e-9):.2f} step/s"
                    )

                if step % args.eval_every == 0:
                    v = evaluate()
                    if v is not None:
                        log(f"  val loss {v:.4f} | ppl {math.exp(min(v, 20)):.2f}")

                if step % args.save_every == 0:
                    ckpt = out / f"compressor_step_{step:06d}.pt"
                    torch.save(model.compressor_state_dict(), ckpt)
                    log(f"  checkpoint -> {ckpt}")

                if step >= args.max_steps:
                    final = out / "compressor_final.pt"
                    torch.save(model.compressor_state_dict(), final)
                    with open(out / "args.json", "w", encoding="utf-8") as fh:
                        json.dump(vars(args), fh, indent=2)
                    v = evaluate()
                    log(f"TERMINÉ step {step} | val {v if v is None else f'{v:.4f}'}")
                    log(f"checkpoint final -> {final}")
                    return 0
        log(f"epoch {epoch} terminé ({step} steps)")
        if args.overfit_batches and step >= args.max_steps:
            return 0


if __name__ == "__main__":
    sys.exit(main())
