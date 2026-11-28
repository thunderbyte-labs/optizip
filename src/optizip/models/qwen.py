"""Qwen3.8 backbone loading and frozen prefix-conditioned LM wrapper.

The backbone is loaded dequantised (``run_compressed=False``) so it can run in
plain transformers without the vLLM NVFP4/FP8 kernels.  All backbone parameters
are frozen; only the prefix (encoder + projector + separator) gets gradients.
"""

from __future__ import annotations

import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from optizip.compression import HierarchicalPrefix

DEFAULT_MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots"
    / "f0b7c9e722f5565102fff8481c99e4d86ae099c7"
)


def strip_quant_wrappers(model: nn.Module) -> int:
    """Restore ``nn.Linear.forward`` for dequantised layers.

    After ``run_compressed=False`` the weights are BF16, but compressed-tensors
    replaced ``forward`` with ``quantized_forward``, which detaches the output
    (``logits.requires_grad == False``).  The dequantised weights are plain
    BF16 tensors, so the standard ``F.linear`` path is sufficient.
    """
    count = 0
    for module in model.modules():
        if (
            isinstance(module, nn.Linear)
            and getattr(module, "quantization_scheme", None) is not None
        ):
            module.forward = types.MethodType(nn.Linear.forward, module)
            count += 1
    return count


def load_backbone(
    model_path: str | Path = DEFAULT_MODEL,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda:0",
    dequantize: bool = True,
    trust_remote_code: bool = True,
    attn_implementation: str = "auto",
    strip_quant: bool = True,
):
    """Load a frozen Qwen3.5 conditional-generation backbone."""
    from transformers import CompressedTensorsConfig, Qwen3_5ForConditionalGeneration

    model_path = str(model_path)
    kwargs = dict(
        dtype=dtype,
        device_map=device,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    if attn_implementation and attn_implementation != "auto":
        kwargs["attn_implementation"] = attn_implementation
    if dequantize:
        kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kwargs)
    model.eval()
    n_stripped = strip_quant_wrappers(model) if strip_quant else 0
    if n_stripped:
        print(f"[wrapper] wrappers quantifiés retirés: {n_stripped}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


class QwenPrefixLM(nn.Module):
    """Hierarchical prefix in front of a frozen Qwen decoder.

    ``forward(context_ids, continuation_ids)`` computes continuation CE: prefix
    positions are masked with ``-100``, and the loss only covers continuation
    tokens.
    """

    def __init__(
        self,
        backbone,
        n_blocks: int = 3,
        kernel_size: int = 5,
        mid_channels: int | None = None,
        norm_groups: int = 1,
        use_projector: bool = True,
        projector_mid: int | None = None,
        use_separator: bool = True,
        prefix_dtype: torch.dtype | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.text_model = backbone.model.language_model
        self.embed_tokens = self.text_model.embed_tokens
        self.lm_head = backbone.lm_head
        self.hidden = backbone.config.text_config.hidden_size

        device = self.embed_tokens.weight.device
        dtype = prefix_dtype or self.embed_tokens.weight.dtype
        self.compressor = HierarchicalPrefix(
            hidden=self.hidden,
            n_blocks=n_blocks,
            kernel_size=kernel_size,
            mid_channels=mid_channels,
            norm_groups=norm_groups,
            use_projector=use_projector,
            projector_mid=projector_mid,
            use_separator=use_separator,
            dtype=dtype,
            device=device,
        )

        if gradient_checkpointing:
            self.text_model.gradient_checkpointing_enable()

        self.assert_backbone_frozen()

    @property
    def prefix(self) -> HierarchicalPrefix:
        """Preferred alias for the trainable module (``compressor`` is legacy)."""
        return self.compressor

    # ------------------------------------------------------------------ utils
    def assert_backbone_frozen(self, allowed_tokens: tuple[str, ...] = ("lora_",)) -> None:
        trainable = [
            name
            for name, p in self.backbone.named_parameters()
            if p.requires_grad
            and not any(token in name for token in allowed_tokens)
        ]
        if trainable:
            raise RuntimeError(f"backbone non gelé: {trainable[:5]}…")

    def trainable_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def n_trainable(self) -> int:
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    def compressor_state_dict(self):
        return {
            "compressor": self.compressor.state_dict(),
            "n_blocks": self.compressor.n_blocks,
            "hidden": self.hidden,
        }

    def load_compressor_state_dict(self, state: dict) -> None:
        self.compressor.load_state_dict(state["compressor"])

    def lora_state_dict(self) -> dict:
        from .adapters import lora_state_dict

        return lora_state_dict(self.backbone)

    def load_lora_state_dict(self, state: dict) -> None:
        from .adapters import load_lora_state

        load_lora_state(self.backbone, state)

    def train(self, mode: bool = True):
        super().train(mode)
        # The backbone must follow train mode for gradient checkpointing to
        # activate (GradientCheckpointingLayer checks self.training).  No
        # dropout is active, so this is safe.
        self.backbone.train(mode)
        return self

    # ----------------------------------------------------------------- forward
    def loss_from_prefix(
        self,
        prefix: torch.Tensor,
        continuation_ids: torch.Tensor,
        return_logits: bool = False,
    ):
        """Continuation CE from an already-built prefix of embeddings.

        ``prefix`` is [B, Lp, H] (compressed, truncated, mean-pooled or full).
        Only positions Lp-1 .. Lp+Lt-1 go through ``lm_head``, i.e. Lt+1
        positions instead of Lp+Lt.
        """
        device = self.embed_tokens.weight.device
        continuation_ids = continuation_ids.to(device)
        with torch.no_grad():
            continuation_embeds = self.embed_tokens(continuation_ids)
        inputs_embeds = torch.cat([prefix, continuation_embeds], dim=1)
        n_prefix = prefix.shape[1]
        n_continuation = continuation_ids.shape[1]

        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=device
        )
        out = self.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out.last_hidden_state
        continuation_hidden = hidden[:, n_prefix - 1 :, :]
        logits = self.lm_head(continuation_hidden)
        loss = F.cross_entropy(
            logits[:, :n_continuation].reshape(-1, logits.shape[-1]),
            continuation_ids.reshape(-1),
        )
        labels = torch.cat(
            [
                torch.full(
                    (inputs_embeds.shape[0], n_prefix),
                    -100,
                    dtype=torch.long,
                    device=device,
                ),
                continuation_ids,
            ],
            dim=1,
        )
        if return_logits:
            return loss, logits, labels
        return loss, labels

    def forward(
        self,
        context_ids: torch.Tensor,
        continuation_ids: torch.Tensor,
        context_embeds: torch.Tensor | None = None,
        return_logits: bool = False,
    ):
        device = self.embed_tokens.weight.device

        context_ids = context_ids.to(device)
        if context_embeds is None:
            with torch.no_grad():
                context_embeds = self.embed_tokens(context_ids)
        compressed = self.compressor(context_embeds)
        return self.loss_from_prefix(compressed, continuation_ids, return_logits)


# Backward-compatible name used by the pre-refactor Stage A code.
QwenHierarchicalLM = QwenPrefixLM
