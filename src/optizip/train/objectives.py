"""Training objectives for the unified runner."""

from __future__ import annotations

import torch


def compute_loss(model, batch: dict, objective: str, reconstruction_target: str = "context"):
    """Return ``(loss, labels)`` for one batch."""
    if objective == "continuation":
        return model(batch["context_ids"], batch["continuation_ids"])

    if objective == "reconstruction":
        if reconstruction_target != "context":
            raise NotImplementedError(
                "reconstruction_target='embeddings' is reserved for a later stage"
            )
        device = model.embed_tokens.weight.device
        context_ids = batch["context_ids"].to(device)
        with torch.no_grad():
            context_embeds = model.embed_tokens(context_ids)
        prefix = model.compressor(context_embeds)
        return model.loss_from_prefix(prefix, context_ids)

    raise ValueError(f"unknown objective: {objective!r}")
