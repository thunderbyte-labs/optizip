"""Tests for the shared evaluation harness and metrics."""

from __future__ import annotations

import math

import torch

from optizip.data import JsonlTextDataset, collate
from optizip.eval import evaluate_prefix_modes, per_sample_nll
from optizip.models import QwenHierarchicalLM

from tests.golden.cases import CharTokenizer, FIXTURE, MockBackbone


def test_evaluate_prefix_modes() -> None:
    torch.manual_seed(0)
    backbone = MockBackbone(97, 16)
    model = QwenHierarchicalLM(backbone, n_blocks=2, mid_channels=8)
    model.eval()

    tokenizer = CharTokenizer()
    dataset = JsonlTextDataset(
        str(FIXTURE),
        tokenizer,
        context_tokens=8,
        continuation_tokens=4,
        shuffle_buffer=0,
        seed=0,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=2, collate_fn=lambda batch: collate(batch, 0)
    )
    results = evaluate_prefix_modes(
        model, loader, ("compressor", "truncation", "meanpool", "full"), max_batches=2
    )
    assert set(results) == {"compressor", "truncation", "meanpool", "full"}
    for mode, values in results.items():
        assert values["n_tokens"] == 16, mode
        assert math.isfinite(values["mean_nll"]), mode
        assert values["ppl"] > 0, mode


def test_per_sample_nll_matches_cross_entropy() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor(
        [
            [1, 2, 3, -100, -100, -100],
            [4, 5, 6, 7, 8, 9],
        ]
    )
    got = per_sample_nll(logits, labels)
    expected = torch.stack(
        [
            torch.nn.functional.cross_entropy(
                logits[index, :-1], labels[index, 1:], ignore_index=-100
            )
            for index in range(labels.size(0))
        ]
    )
    assert torch.allclose(got, expected, atol=1e-6)
