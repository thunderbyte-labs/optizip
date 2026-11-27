"""Small explicit invariants, for readable failures on top of the golden file."""

from __future__ import annotations

import torch

import optizip.compression as H
from optizip.data import JsonlTextDataset, TokenChunkDataset, collate
from optizip.models import QwenHierarchicalLM

from tests.golden.cases import CharTokenizer, MockBackbone
from tests.golden.cases import FIXTURE


def test_encoder_output_lengths() -> None:
    for n_blocks in (1, 2, 3, 4):
        for length in (2, 17, 64, 1000, 1001, 2048):
            expected = length
            for _ in range(n_blocks):
                expected = (expected + 1) // 2
            assert H.HierarchicalEncoder.output_length(length, n_blocks) == expected


def test_projector_starts_as_identity() -> None:
    torch.manual_seed(0)
    projector = H.Projector(16, 16)
    x = torch.randn(2, 8, 16)
    assert torch.equal(projector(x), x)


def test_wrapper_masks_prefix_and_freezes_backbone() -> None:
    torch.manual_seed(0)
    backbone = MockBackbone(97, 16)
    model = QwenHierarchicalLM(backbone, n_blocks=2, mid_channels=8)
    ctx = torch.randint(0, 97, (2, 64))
    cont = torch.randint(0, 97, (2, 8))

    loss, labels = model(ctx, cont)
    prefix_len = model.compressor.output_length(64)
    assert labels.shape == (2, prefix_len + 8)
    assert (labels[:, :prefix_len] == -100).all()
    assert torch.equal(labels[:, prefix_len:], cont)

    loss.backward()
    assert model.compressor.encoder.blocks[0].conv1.weight.grad is not None
    assert model.compressor.projector.l2.weight.grad is not None
    assert model.compressor.separator.grad is not None
    assert all(p.grad is None for p in backbone.parameters())


def test_jsonl_dataset_and_collate() -> None:
    tokenizer = CharTokenizer()
    dataset = JsonlTextDataset(
        str(FIXTURE),
        tokenizer,
        context_tokens=8,
        continuation_tokens=4,
        shuffle_buffer=0,
        seed=0,
    )
    samples = list(dataset)
    assert [sample["id"] for sample in samples] == ["d1", "d2", "d3", "d4", "d5"]
    assert all(sample["context_ids"].shape == (8,) for sample in samples)

    batch = collate(samples[:2], pad_token_id=0)
    assert batch["context_ids"].shape == (2, 8)
    assert batch["continuation_ids"].shape == (2, 4)
    assert batch["ids"] == ["d1", "d2"]


def test_token_chunk_dataset() -> None:
    chunk = TokenChunkDataset(
        "abcdefghijklmnopqrstuvwx",
        CharTokenizer(),
        context_tokens=8,
        continuation_tokens=4,
        stride=8,
    )
    assert len(chunk) == 2
    assert chunk[0]["context_ids"].shape == (8,)
    assert chunk[0]["continuation_ids"].shape == (4,)
