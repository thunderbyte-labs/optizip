"""Build the prefix of embeddings for each evaluation baseline."""

from __future__ import annotations

import torch
import torch.nn.functional as F

ALL_MODES = ["compressor", "truncation", "meanpool", "full"]


def build_prefix(model, context_ids: torch.Tensor, mode: str, target_len: int) -> torch.Tensor:
    """Return the prefix embeddings for ``mode``.

    Modes:
        compressor: hierarchical prefix (trained).
        truncation: last ``target_len`` context tokens, uncompressed.
        meanpool:   adaptive mean-pool of the context to ``target_len`` tokens.
        full:       full context, uncompressed (upper bound).
    """
    if mode == "compressor":
        return model.compressor(model.embed_tokens(context_ids))
    if mode == "truncation":
        return model.embed_tokens(context_ids[:, -target_len:])
    if mode == "meanpool":
        embeds = model.embed_tokens(context_ids).transpose(1, 2)
        embeds = F.adaptive_avg_pool1d(embeds.float(), target_len).to(embeds.dtype)
        return embeds.transpose(1, 2)
    if mode == "full":
        return model.embed_tokens(context_ids)
    raise ValueError(f"unknown prefix mode: {mode!r}")
