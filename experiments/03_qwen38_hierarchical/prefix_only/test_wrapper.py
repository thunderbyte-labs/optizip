"""Test du wrapper Stage A avec un backbone factice (sans charger Qwen)."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from wrapper import QwenHierarchicalLM


class MockTextModel(nn.Module):
    def __init__(self, vocab: int, hidden: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def forward(self, inputs_embeds, attention_mask=None, use_cache=False):
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class MockBackbone(nn.Module):
    def __init__(self, vocab: int = 97, hidden: int = 32):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
        self.model = SimpleNamespace(language_model=MockTextModel(vocab, hidden))
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def test_forward_backward():
    torch.manual_seed(0)
    vocab, hidden = 97, 32
    backbone = MockBackbone(vocab, hidden)
    model = QwenHierarchicalLM(backbone, n_blocks=2, use_separator=True)
    model.train()

    B, Lc, Lt = 2, 64, 16
    ctx = torch.randint(0, vocab, (B, Lc))
    cont = torch.randint(0, vocab, (B, Lt))
    loss, labels = model(ctx, cont)

    assert torch.isfinite(loss), loss
    assert labels.shape == (B, model.compressor.output_length(Lc) + Lt)
    assert (labels[:, : model.compressor.output_length(Lc)] == -100).all()

    loss.backward()
    assert model.compressor.encoder.blocks[0].conv1.weight.grad is not None
    assert model.compressor.projector.l2.weight.grad is not None
    assert model.compressor.separator.grad is not None
    assert all(p.grad is None for _, p in backbone.named_parameters())


def test_loss_from_prefix_baselines():
    torch.manual_seed(0)
    vocab, hidden = 97, 32
    backbone = MockBackbone(vocab, hidden)
    model = QwenHierarchicalLM(backbone, n_blocks=2)
    B, Lc, Lt = 2, 64, 8
    ctx = torch.randint(0, vocab, (B, Lc))
    cont = torch.randint(0, vocab, (B, Lt))

    target = model.compressor.output_length(Lc)
    prefixes = {
        "truncation": model.embed_tokens(ctx[:, -target:]),
        "meanpool": torch.nn.functional.adaptive_avg_pool1d(
            model.embed_tokens(ctx).transpose(1, 2), target
        ).transpose(1, 2),
        "full": model.embed_tokens(ctx),
    }
    for name, prefix in prefixes.items():
        loss, _ = model.loss_from_prefix(prefix, cont)
        assert torch.isfinite(loss), (name, loss)
        print(f"{name}: loss={loss.item():.4f}")


if __name__ == "__main__":
    test_forward_backward()
    test_loss_from_prefix_baselines()
    print("wrapper tests OK")
