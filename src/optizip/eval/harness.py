"""Evaluation harness: continuation PPL for every prefix strategy."""

from __future__ import annotations

import math

import torch

from .prefix import ALL_MODES, build_prefix


def evaluate_prefix_modes(
    model,
    loader,
    modes: list[str] | tuple[str, ...] = ALL_MODES,
    *,
    target_len: int | None = None,
    max_batches: int | None = None,
) -> dict:
    """Evaluate continuation NLL/PPL for each prefix mode.

    Returns ``{mode: {"mean_nll": float, "ppl": float, "n_tokens": int}}``.
    """
    modes = list(modes)
    unknown = set(modes) - set(ALL_MODES)
    if unknown:
        raise ValueError(f"unknown modes: {sorted(unknown)}")

    device = model.embed_tokens.weight.device
    stats = {mode: {"nll": 0.0, "tokens": 0} for mode in modes}

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            context_ids = batch["context_ids"].to(device)
            continuation_ids = batch["continuation_ids"].to(device)
            batch_target_len = (
                target_len
                if target_len is not None
                else model.compressor.output_length(context_ids.shape[1])
            )
            for mode in modes:
                prefix = build_prefix(model, context_ids, mode, batch_target_len)
                loss, labels = model.loss_from_prefix(prefix, continuation_ids)
                n_tokens = (labels[:, 1:] != -100).sum().item()
                stats[mode]["nll"] += loss.item() * n_tokens
                stats[mode]["tokens"] += n_tokens

    results = {}
    for mode in modes:
        mean_nll = stats[mode]["nll"] / max(1, stats[mode]["tokens"])
        results[mode] = {
            "mean_nll": mean_nll,
            "ppl": math.exp(mean_nll),
            "n_tokens": stats[mode]["tokens"],
        }
    return results
