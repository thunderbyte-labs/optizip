"""CPU tests for the LoRA adapters (Qwen hybrid-attention aware)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from optizip.eval import build_prefix
from optizip.models import AdapterSpec, QwenPrefixLM, apply_adapters, load_lora_state, lora_state_dict
from optizip.run import run_experiment
from optizip.train import Phase
from optizip.train.policy import TrainablePolicy

from tests.golden.cases import FIXTURE, CharTokenizer


# ---------------------------------------------------------------------------
# mock backbone: 3 linear-attention layers then 1 full-attention layer
# ---------------------------------------------------------------------------
class MockFullAttention(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.q_proj(x) + self.k_proj(x) + self.v_proj(x)
        return self.o_proj(mixed) * 0.01


class MockLinearAttention(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(hidden, hidden, bias=False)
        self.in_proj_z = nn.Linear(hidden, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.in_proj_qkv(x) + self.in_proj_z(x)
        return self.out_proj(mixed) * 0.01


class MockLayer(nn.Module):
    def __init__(self, hidden: int, full_attention: bool) -> None:
        super().__init__()
        if full_attention:
            self.self_attn = MockFullAttention(hidden)
        else:
            self.linear_attn = MockLinearAttention(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.self_attn if hasattr(self, "self_attn") else self.linear_attn
        return x + attention(x)


class MockLoraTextModel(nn.Module):
    def __init__(self, vocab: int, hidden: int, n_layers: int = 6) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            MockLayer(hidden, full_attention=(index % 4 == 3))
            for index in range(n_layers)
        )
        self.gradient_checkpointing = False

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def forward(self, inputs_embeds, attention_mask=None, use_cache=False):
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class MockLoraInner(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.language_model = MockLoraTextModel(vocab, hidden)


class MockLoraBackbone(nn.Module):
    def __init__(self, vocab: int = 97, hidden: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
        self.model = MockLoraInner(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


HYBRID_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


def _spec(**overrides) -> AdapterSpec:
    defaults = dict(
        enabled=True,
        rank=4,
        alpha=8,
        layers=6,
        targets=HYBRID_TARGETS,
    )
    defaults.update(overrides)
    return AdapterSpec(**defaults)


def _contexts(vocab: int = 97, length: int = 32):
    generator = torch.Generator().manual_seed(5)
    context = torch.randint(0, vocab, (2, length), generator=generator)
    continuation = torch.randint(
        0, vocab, (2, 4), generator=torch.Generator().manual_seed(6)
    )
    return context, continuation


def _logits(model: QwenPrefixLM, context, continuation):
    target_len = model.compressor.output_length(context.shape[1])
    prefix = build_prefix(model, context, "compressor", target_len)
    _, logits, _ = model.loss_from_prefix(prefix, continuation, return_logits=True)
    return logits


def test_hybrid_targets_wrap_nineeteen_modules() -> None:
    torch.manual_seed(0)
    backbone = MockLoraBackbone()
    wrapped = apply_adapters(backbone, _spec())
    # layers 0,1,2,4,5: 3 projections each = 15; layer 3: q/k/v/o = 4.
    assert wrapped == 19


def test_zero_init_lora_is_bit_identical() -> None:
    torch.manual_seed(0)
    backbone = MockLoraBackbone()
    model = QwenPrefixLM(backbone, n_blocks=2, mid_channels=8, use_separator=True)
    model.eval()
    context, continuation = _contexts()

    with torch.no_grad():
        before = _logits(model, context, continuation)

    apply_adapters(model.backbone, _spec())
    model.eval()
    with torch.no_grad():
        after = _logits(model, context, continuation)

    assert torch.equal(before, after)


def test_nonzero_b_changes_output() -> None:
    torch.manual_seed(0)
    backbone = MockLoraBackbone()
    model = QwenPrefixLM(backbone, n_blocks=2, mid_channels=8, use_separator=True)
    model.eval()
    context, continuation = _contexts()

    with torch.no_grad():
        before = _logits(model, context, continuation)

    apply_adapters(model.backbone, _spec())
    with torch.no_grad():
        for name, parameter in model.backbone.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.02)
    model.eval()
    with torch.no_grad():
        after = _logits(model, context, continuation)

    assert not torch.equal(before, after)


def test_policy_only_trains_prefix_and_lora() -> None:
    torch.manual_seed(0)
    backbone = MockLoraBackbone()
    model = QwenPrefixLM(backbone, n_blocks=2, mid_channels=8, use_separator=True)
    apply_adapters(model.backbone, _spec())

    policy = TrainablePolicy(train_prefix=True, train_lora=True)
    trainable = policy.apply(model)
    assert trainable

    for name, parameter in model.backbone.named_parameters():
        assert parameter.requires_grad == ("lora_" in name), name
    for parameter in model.compressor.parameters():
        assert parameter.requires_grad
    model.assert_backbone_frozen()


def test_lora_state_roundtrip() -> None:
    torch.manual_seed(0)
    backbone = MockLoraBackbone()
    apply_adapters(backbone, _spec())
    with torch.no_grad():
        for name, parameter in backbone.named_parameters():
            if "lora_" in name:
                parameter.normal_(0, 0.05)

    state = lora_state_dict(backbone)
    assert state
    assert all(tensor.device.type == "cpu" for tensor in state.values())

    torch.manual_seed(1)
    other = MockLoraBackbone()
    apply_adapters(other, _spec())
    load_lora_state(other, state)
    for name, parameter in other.named_parameters():
        if "lora_" in name:
            assert torch.equal(parameter.cpu(), state[name])


# ---------------------------------------------------------------------------
# runner integration
# ---------------------------------------------------------------------------
def _run(tmp_path: Path, **overrides):
    kwargs = dict(
        variant="prefix_lora",
        run_name="lora-test",
        output_dir=str(tmp_path / "run"),
        model="unused",
        backbone_factory=MockLoraBackbone,
        tokenizer_factory=CharTokenizer,
        n_blocks=2,
        mid_channels=8,
        context_tokens=8,
        continuation_tokens=4,
        train_data=str(FIXTURE),
        val_data=str(FIXTURE),
        batch_size=2,
        grad_accum=1,
        eval_batch_size=2,
        eval_batches=1,
        eval_max_batches=1,
        eval_every=1,
        save_every=1,
        log_every=0,
        seed=0,
        lora=True,
        lora_rank=4,
        lora_alpha=8,
        lora_layers=6,
        lora_targets=HYBRID_TARGETS,
        lr_prefix=1e-3,
        lr_lora=1e-3,
        save_optimizer=False,
        phases=(Phase(name="lm", objective="continuation", max_steps=1),),
    )
    kwargs.update(overrides)
    return run_experiment(**kwargs)


def test_runner_saves_lora_component_and_standalone_file(tmp_path: Path) -> None:
    result = _run(tmp_path)
    payload = torch.load(result.checkpoint, map_location="cpu", weights_only=False)
    assert "lora" in payload["components"]
    assert payload["adapter_spec"]["rank"] == 4
    assert sorted(payload["adapter_spec"]["layers"]) == [0, 1, 2, 3, 4, 5]
    assert payload["adapter_spec"]["targets"] == list(HYBRID_TARGETS)
    assert (result.run_dir / "lora_adapters_final.pt").exists()
    assert (result.run_dir / "lora_adapters.pt").exists()

    adapter = torch.load(
        result.run_dir / "lora_adapters_final.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert adapter["kind"] == "optizip.lora"
    assert adapter["spec"]["rank"] == 4
    assert set(adapter["state_dict"]) == set(payload["components"]["lora"])


def test_runner_reloads_lora_for_eval(tmp_path: Path) -> None:
    trained = _run(tmp_path / "train")

    lora_eval = _run(
        tmp_path / "eval-lora",
        mode="eval",
        init_from=str(trained.checkpoint),
        phases=(Phase(name="lm", objective="continuation", max_steps=1),),
    )
    assert lora_eval.eval is not None and "compressor" in lora_eval.eval

    # The same bundle can be evaluated with the prefix alone.
    prefix_eval = _run(
        tmp_path / "eval-prefix",
        mode="eval",
        lora=False,
        init_from=str(trained.checkpoint),
        phases=(Phase(name="lm", objective="continuation", max_steps=1),),
    )
    assert prefix_eval.eval is not None and "compressor" in prefix_eval.eval


def test_runner_rejects_mismatched_lora_spec(tmp_path: Path) -> None:
    trained = _run(tmp_path / "train")

    with pytest.raises(ValueError, match="LoRA spec differs"):
        _run(
            tmp_path / "bad",
            mode="eval",
            init_from=str(trained.checkpoint),
            lora_rank=8,
            phases=(Phase(name="lm", objective="continuation", max_steps=1),),
        )


def test_config_lora_file_loads() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "03_qwen38_hierarchical"
        / "configs"
        / "prefix_lora.json"
    )
    from optizip.train import RunConfig

    config = RunConfig(**json.loads(path.read_text(encoding="utf-8")))
    assert config.lora is True
    assert config.mid_channels == 5120
    assert config.lora_layers == 6
    assert "in_proj_qkv" in config.lora_targets
