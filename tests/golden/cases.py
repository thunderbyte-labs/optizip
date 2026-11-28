"""Characterization cases for the pre-refactor prefix-only code.

`capture.py` writes these results to `prefix_only_fast.json`.  After the
refactor, the same cases must produce the same values.  Treat the JSON as a
frozen baseline: only regenerate it when a behavior change is intentional and
reviewed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PREFIX_ONLY = ROOT / "experiments" / "03_qwen38_hierarchical" / "prefix_only"
for _path in (ROOT, SRC, PREFIX_ONLY):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import optizip.compression as H  # noqa: E402
from config import build_argparser  # noqa: E402
from optizip.data import JsonlTextDataset, TokenChunkDataset, collate  # noqa: E402
from optizip.eval import build_prefix  # noqa: E402
from optizip.models import QwenHierarchicalLM  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tiny.jsonl"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tensor_record(t: torch.Tensor) -> dict:
    """A small, exact fingerprint of a tensor."""
    t = t.detach().cpu().contiguous()
    if t.dtype.is_floating_point:
        arr = t.to(torch.float64).numpy()
    else:
        arr = t.to(torch.int64).numpy()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "sum": float(arr.sum()),
        "mean": float(arr.mean()),
    }


def _randn(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=torch.float32)


class CharTokenizer:
    """Deterministic tokenizer for data tests (no transformers needed)."""

    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [1 + (ord(ch) % 31) for ch in text]}


class MockTextModel(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def forward(self, inputs_embeds, attention_mask=None, use_cache=False):
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class MockInner(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.language_model = MockTextModel(vocab, hidden)


class MockBackbone(nn.Module):
    def __init__(self, vocab: int = 97, hidden: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
        self.model = MockInner(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------
def _blocks() -> dict:
    out: dict = {}

    torch.manual_seed(0)
    block = H.ResidualConvBlock(16, kernel_size=5)
    x = _randn((2, 16, 64), seed=1)
    y = block(x)
    out["residual.forward"] = _tensor_record(y)
    y.float().pow(2).mean().backward()
    out["residual.grad.conv1"] = _tensor_record(block.conv1.weight.grad)
    out["residual.grad.conv2"] = _tensor_record(block.conv2.weight.grad)

    for n_blocks in (1, 2, 3, 4):
        torch.manual_seed(n_blocks)
        enc = H.HierarchicalEncoder(16, n_blocks=n_blocks, kernel_size=5)
        for length in (2, 17, 64, 1001):
            x = _randn((2, length, 16), seed=1000 + 10 * n_blocks + length)
            y = enc(x)
            out[f"encoder.n{n_blocks}.L{length}"] = _tensor_record(y)
            out[f"encoder.n{n_blocks}.L{length}.expected_len"] = (
                H.HierarchicalEncoder.output_length(length, n_blocks)
            )

    torch.manual_seed(7)
    enc_b = H.HierarchicalEncoder(16, n_blocks=2, mid_channels=8)
    out["encoder.bottleneck"] = _tensor_record(enc_b(_randn((1, 64, 16), seed=7)))
    return out


def _compressor() -> dict:
    torch.manual_seed(11)
    comp = H.HierarchicalCompressor(
        hidden=16, n_blocks=2, mid_channels=8, use_separator=True
    )
    y = comp(_randn((2, 64, 16), seed=11))
    return {
        "forward": _tensor_record(y),
        "output_length": comp.output_length(64),
        "compression_ratio": comp.compression_ratio,
        "trainable_params": comp.num_trainable_params(),
    }


def _projector() -> dict:
    out: dict = {}

    torch.manual_seed(0)
    proj = H.Projector(16, 16)
    x = _randn((2, 8, 16), seed=2)
    y = proj(x)
    out["identity_init"] = _tensor_record(y)
    out["identity_equals_input"] = bool(torch.equal(y, x))
    y.float().pow(2).mean().backward()
    out["grad.l1"] = _tensor_record(proj.l1.weight.grad)
    out["grad.l2"] = _tensor_record(proj.l2.weight.grad)

    torch.manual_seed(3)
    mlp = H.Projector(16, 24)
    with torch.no_grad():
        nn.init.normal_(mlp.l2.weight, std=0.02)
    out["mlp"] = _tensor_record(mlp(x))
    return out


def _wrapper() -> dict:
    torch.manual_seed(0)
    vocab, hidden = 97, 16
    backbone = MockBackbone(vocab, hidden)
    model = QwenHierarchicalLM(
        backbone, n_blocks=2, mid_channels=8, use_separator=True
    )
    model.train()

    gen_ctx = torch.Generator().manual_seed(5)
    gen_cont = torch.Generator().manual_seed(6)
    ctx = torch.randint(0, vocab, (2, 64), generator=gen_ctx)
    cont = torch.randint(0, vocab, (2, 8), generator=gen_cont)

    loss, labels = model(ctx, cont)
    out = {
        "loss": float(loss.item()),
        "labels": _tensor_record(labels),
        "trainable": model.n_trainable(),
    }
    loss.backward()
    out["grad.conv1"] = _tensor_record(model.compressor.encoder.blocks[0].conv1.weight.grad)
    out["grad.projector_l2"] = _tensor_record(model.compressor.projector.l2.weight.grad)
    out["grad.separator"] = _tensor_record(model.compressor.separator.grad)
    out["backbone_has_grads"] = any(
        p.grad is not None for _, p in backbone.named_parameters()
    )

    state = model.compressor_state_dict()
    out["state_keys"] = sorted(state["compressor"].keys())
    out["state_digests"] = {
        key: _tensor_record(value)
        for key, value in state["compressor"].items()
        if torch.is_tensor(value)
    }
    out["state_n_blocks"] = state["n_blocks"]
    out["state_hidden"] = state["hidden"]
    return out


def _prefix_modes() -> dict:
    torch.manual_seed(0)
    backbone = MockBackbone(97, 16)
    model = QwenHierarchicalLM(
        backbone, n_blocks=2, mid_channels=8, use_separator=True
    )
    ctx = torch.randint(
        0, 97, (2, 64), generator=torch.Generator().manual_seed(9)
    )
    cont = torch.randint(
        0, 97, (2, 8), generator=torch.Generator().manual_seed(10)
    )
    target_len = model.compressor.output_length(64)
    out: dict = {"target_len": target_len}
    for mode in ("compressor", "truncation", "meanpool", "full"):
        prefix = build_prefix(model, ctx, mode, target_len)
        out[mode] = _tensor_record(prefix)
        loss, _ = model.loss_from_prefix(prefix, cont)
        out[f"loss.{mode}"] = float(loss.item())
    return out


def _data() -> dict:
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
    out: dict = {
        "samples": [
            {
                "id": sample["id"],
                "context": sample["context_ids"].tolist(),
                "continuation": sample["continuation_ids"].tolist(),
            }
            for sample in samples
        ]
    }

    batch = collate(samples[:2], pad_token_id=0)
    out["collate.context"] = _tensor_record(batch["context_ids"])
    out["collate.continuation"] = _tensor_record(batch["continuation_ids"])
    out["collate.ids"] = batch["ids"]

    chunk = TokenChunkDataset(
        "abcdefghijklmnopqrstuvwx",
        tokenizer,
        context_tokens=8,
        continuation_tokens=4,
        stride=8,
    )
    out["chunk"] = [
        {
            "context": chunk[i]["context_ids"].tolist(),
            "continuation": chunk[i]["continuation_ids"].tolist(),
        }
        for i in range(len(chunk))
    ]
    return out


def _config() -> dict:
    args = build_argparser("golden").parse_args([])
    return {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }


def _exp1_adapter() -> dict:
    path = ROOT / "src" / "optizip" / "adapters" / "optical.py"
    spec = importlib.util.spec_from_file_location("optizip_exp1_optical_adapter", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    torch.manual_seed(0)
    adapter = module.OpticalAdapter(in_dim=8, out_dim=16)
    y = adapter(_randn((2, 5, 8), seed=4))
    out = {"forward": _tensor_record(y)}
    y.float().pow(2).mean().backward()
    out["grad.proj.0"] = _tensor_record(adapter.proj[0].weight.grad)
    out["grad.proj.2"] = _tensor_record(adapter.proj[2].weight.grad)
    return out


def build_cases() -> dict:
    torch.set_num_threads(1)
    return {
        "blocks": _blocks(),
        "compressor": _compressor(),
        "projector": _projector(),
        "wrapper": _wrapper(),
        "prefix_modes": _prefix_modes(),
        "data": _data(),
        "config": _config(),
        "exp1_adapter": _exp1_adapter(),
    }
