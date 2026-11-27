"""Typing protocol implemented by prefix-conditioned language models."""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn


class PrefixLM(Protocol):
    """A frozen LM that consumes a continuous prefix and scores a continuation."""

    embed_tokens: nn.Module
    lm_head: nn.Module

    def loss_from_prefix(
        self,
        prefix: torch.Tensor,
        continuation_ids: torch.Tensor,
        return_logits: bool = False,
    ): ...
