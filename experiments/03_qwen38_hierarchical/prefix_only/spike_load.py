#!/usr/bin/env python3
"""M0 — spike de chargement du backbone Qwen3.8-27B-NVFP4 (gelé).

But : vérifier qu'on peut charger le checkpoint NVFP4/FP8 avec transformers +
compressed-tensors sur le GB10, puis faire un forward `inputs_embeds` et
(optionnellement) un backward à travers un préfixe « compressé » factice.

Ce script ne fait AUCUN entraînement : il mesure la faisabilité (temps, VRAM).

Exemples :
    python stage_a/spike_load.py --forward-only
    python stage_a/spike_load.py --seq-len 128 --backward
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

DEFAULT_MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots"
    / "f0b7c9e722f5565102fff8481c99e4d86ae099c7"
)


def human_gb(n: int) -> str:
    return f"{n / 1024**3:.2f} GiB"


def log(msg: str) -> None:
    print(f"[spike] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--seq-len", type=int, default=64, help="longueur du contexte factice")
    ap.add_argument("--forward-only", action="store_true", help="s'arrêter après le forward")
    ap.add_argument("--backward", action="store_true", help="tester le backward via inputs_embeds")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument(
        "--keep-compressed",
        action="store_true",
        help="garder les poids quantifiés (nécessite les kernels vLLM ; échoue en transformers seul)",
    )
    args = ap.parse_args()

    if not Path(args.model).exists():
        log(f"ERREUR: modèle introuvable: {args.model}")
        return 2

    try:
        import compressed_tensors  # noqa: F401
    except Exception:
        log("ERREUR: `compressed-tensors` n'est pas installé dans ce venv.")
        log("        → pip install compressed-tensors")
        return 2

    from transformers import (
        AutoTokenizer,
        CompressedTensorsConfig,
        Qwen3_5ForConditionalGeneration,
    )
    from wrapper import strip_quant_wrappers

    dtype = getattr(torch, args.dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device} dtype={dtype}")
    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)} | cc={torch.cuda.get_device_capability(0)}")

    t0 = time.time()
    log("chargement du tokenizer…")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    run_compressed = bool(args.keep_compressed)
    qconfig = CompressedTensorsConfig(run_compressed=run_compressed)
    log(f"chargement du modèle (run_compressed={run_compressed}, peut prendre plusieurs minutes)…")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="cuda:0" if device == "cuda" else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        quantization_config=qconfig,
    )
    model.eval()
    n_stripped = strip_quant_wrappers(model)
    log(f"wrappers quantifiés retirés: {n_stripped}")
    load_s = time.time() - t0
    log(f"modèle chargé en {load_s:.1f} s")

    try:
        w = model.model.language_model.layers[0].linear_attn.in_proj_qkv.weight
        log(f"dtype poids layer0.linear_attn.in_proj_qkv: {w.dtype}")
    except Exception as e:  # noqa: BLE001
        log(f"(inspection dtype impossible: {e})")

    cfg = model.config
    text_cfg = cfg.text_config
    log(
        "config: hidden=%d layers=%d vocab=%d bos=%s eos=%s tie=%s"
        % (
            text_cfg.hidden_size,
            text_cfg.num_hidden_layers,
            text_cfg.vocab_size,
            text_cfg.bos_token_id,
            text_cfg.eos_token_id,
            getattr(cfg, "tie_word_embeddings", None),
        )
    )

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"paramètres: total={n_total:,} trainable={n_train:,}")
    log(f"mémoire CUDA allouée après chargement: {human_gb(torch.cuda.memory_allocated())}")

    # Gel complet.
    for p in model.parameters():
        p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"après gel: trainable={n_train}")

    text_model = model.model.language_model
    embed = text_model.embed_tokens
    lm_head = model.lm_head

    text = (
        "The history of optical context compression begins with a simple question: "
        "can a language model read a long document more efficiently if the document is "
        "first compressed into a small number of continuous tokens? "
    ) * 8
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] < args.seq_len:
        ids = ids.repeat(1, (args.seq_len // ids.shape[1]) + 2)
    ids = ids[:, : args.seq_len].to(device)
    log(f"input_ids: {tuple(ids.shape)}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        embeds = embed(ids)
        log(f"embeds: {tuple(embeds.shape)} dtype={embeds.dtype}")

        t1 = time.time()
        out = text_model(inputs_embeds=embeds, use_cache=False)
        hidden = out.last_hidden_state
        logits = lm_head(hidden)
        fwd_s = time.time() - t1
        log(f"forward OK en {fwd_s:.2f} s | hidden={tuple(hidden.shape)} logits={tuple(logits.shape)}")

        if device == "cuda":
            log(f"VRAM pic forward: {human_gb(torch.cuda.max_memory_allocated())}")

    if args.forward_only:
        log("TERMINÉ (forward-only)")
        return 0

    if not args.backward:
        log("forward terminé. Relancer avec --backward pour tester le gradient.")
        return 0

    # Backward à travers un préfixe « compressé » factice.
    log("test du backward via inputs_embeds (préfixe factice requires_grad)…")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 25 % de préfixe compressé, le reste des embeddings texte gelés.
    n_prefix = max(1, ids.shape[1] // 4)
    prefix = torch.randn(
        1, n_prefix, text_cfg.hidden_size, device=device, dtype=dtype, requires_grad=True
    )
    rest = embed(ids[:, n_prefix:]).detach()
    full = torch.cat([prefix, rest], dim=1)
    labels = ids.clone()
    labels[:, :n_prefix] = -100

    t2 = time.time()
    log(f"diag: full.requires_grad={full.requires_grad} | text_model.training={text_model.training} "
        f"| hf_hook={hasattr(text_model, '_hf_hook')}")
    out = text_model(inputs_embeds=full, use_cache=False)
    hidden = out.last_hidden_state
    log(f"diag: hidden.requires_grad={hidden.requires_grad} | grad_fn={type(hidden.grad_fn).__name__}")
    logits = lm_head(hidden)
    log(f"diag: logits.requires_grad={logits.requires_grad} | grad_fn={type(logits.grad_fn).__name__}")
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    log(f"diag: loss.requires_grad={loss.requires_grad} | grad_fn={type(loss.grad_fn).__name__}")
    loss.backward()
    bwd_s = time.time() - t2
    ok = prefix.grad is not None and torch.isfinite(prefix.grad).all()
    log(f"backward OK en {bwd_s:.2f} s | loss={loss.item():.4f} | grad_ok={ok}")
    log(f"grad norm préfixe: {prefix.grad.norm().item():.4f}")
    if device == "cuda":
        log(f"VRAM pic backward: {human_gb(torch.cuda.max_memory_allocated())}")

    log("TERMINÉ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
