"""Wrapper Stage A : backbone Qwen3.8 gelé + encodeur hiérarchique entraînable.

Le backbone est chargé déquantifié (run_compressed=False) pour pouvoir tourner
en transformers seul, sans les kernels NVFP4/FP8 de vLLM. Tous ses paramètres
sont gelés ; seuls l'encodeur, le projecteur et le séparateur reçoivent du
gradient.
"""

from __future__ import annotations

import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from hierarchical import HierarchicalCompressor

DEFAULT_MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots"
    / "f0b7c9e722f5565102fff8481c99e4d86ae099c7"
)


def strip_quant_wrappers(model: nn.Module) -> int:
    """Restaure `nn.Linear.forward` pour les couches déquantifiées.

    Après `run_compressed=False`, les poids sont en BF16 mais compressed-tensors
    a remplacé `forward` par `quantized_forward`, qui détache la sortie
    (`logits.requires_grad == False`). On rétablit le forward standard ; les
    poids déquantifiés étant de simples tenseurs BF16, `F.linear` suffit.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, nn.Linear) and getattr(module, "quantization_scheme", None) is not None:
            module.forward = types.MethodType(nn.Linear.forward, module)
            count += 1
    return count


def load_backbone(
    model_path: str | Path = DEFAULT_MODEL,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda:0",
    dequantize: bool = True,
    trust_remote_code: bool = True,
):
    """Charge `Qwen3_5ForConditionalGeneration` et gèle tous ses paramètres."""
    from transformers import CompressedTensorsConfig, Qwen3_5ForConditionalGeneration

    model_path = str(model_path)
    kwargs = dict(
        dtype=dtype,
        device_map=device,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    if dequantize:
        kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kwargs)
    model.eval()
    n_stripped = strip_quant_wrappers(model)
    if n_stripped:
        print(f"[wrapper] wrappers quantifiés retirés: {n_stripped}")
    for p in model.parameters():
        p.requires_grad = False
    return model


class QwenHierarchicalLM(nn.Module):
    """Encodeur hiérarchique + projecteur devant le décodeur Qwen gelé.

    forward(context_ids, continuation_ids) calcule la CE de continuation :
    les positions du préfixe compressé sont masquées (-100), la loss ne porte
    que sur les tokens de continuation.
    """

    def __init__(
        self,
        backbone,
        n_blocks: int = 3,
        mid_channels: int | None = None,
        use_separator: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        # Garantit le gel même si l'appelant ne l'a pas fait.
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.text_model = backbone.model.language_model
        self.embed_tokens = self.text_model.embed_tokens
        self.lm_head = backbone.lm_head
        self.hidden = backbone.config.text_config.hidden_size

        device = self.embed_tokens.weight.device
        dtype = self.embed_tokens.weight.dtype
        self.compressor = HierarchicalCompressor(
            hidden=self.hidden,
            n_blocks=n_blocks,
            mid_channels=mid_channels,
            use_separator=use_separator,
            dtype=dtype,
            device=device,
        )

        if gradient_checkpointing:
            self.text_model.gradient_checkpointing_enable()

        self.assert_backbone_frozen()

    # ------------------------------------------------------------------ utils
    def assert_backbone_frozen(self) -> None:
        trainable = [n for n, p in self.backbone.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"backbone non gelé: {trainable[:5]}…")

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def compressor_state_dict(self):
        return {
            "compressor": self.compressor.state_dict(),
            "n_blocks": self.compressor.n_blocks,
            "hidden": self.hidden,
        }

    def load_compressor_state_dict(self, state: dict) -> None:
        self.compressor.load_state_dict(state["compressor"])

    def train(self, mode: bool = True):
        super().train(mode)
        # Le backbone doit suivre le mode train pour que le gradient checkpointing
        # s'active (`GradientCheckpointingLayer` teste `self.training`). Aucun
        # dropout n'est actif (attention_dropout=0.0), donc c'est sans risque.
        self.backbone.train(mode)
        return self

    # ----------------------------------------------------------------- forward
    def loss_from_prefix(self, prefix: torch.Tensor, continuation_ids: torch.Tensor,
                         return_logits: bool = False):
        """CE de continuation à partir d'un préfixe d'embeddings déjà construit.

        `prefix` : [B, Lp, H] (compressé, tronqué, mean-poolé ou complet).

        Optimisation : on ne passe dans `lm_head` que les positions utiles
        (Lp-1 .. fin), soit Lt+1 positions au lieu de Lp+Lt. La prédiction du
        token de continuation i vient de la position Lp-1+i.
        """
        device = self.embed_tokens.weight.device
        continuation_ids = continuation_ids.to(device)
        with torch.no_grad():
            cont_embeds = self.embed_tokens(continuation_ids)
        inputs_embeds = torch.cat([prefix, cont_embeds], dim=1)
        n_prefix = prefix.shape[1]
        n_cont = continuation_ids.shape[1]

        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=device
        )
        out = self.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out.last_hidden_state
        # Positions Lp-1 .. Lp+Lt-1 : prédiction des Lt tokens de continuation.
        cont_hidden = hidden[:, n_prefix - 1 :, :]
        logits = self.lm_head(cont_hidden)  # [B, Lt+1, V]
        loss = F.cross_entropy(
            logits[:, :n_cont].reshape(-1, logits.shape[-1]),
            continuation_ids.reshape(-1),
        )
        labels = torch.cat(
            [
                torch.full((inputs_embeds.shape[0], n_prefix), -100,
                           dtype=torch.long, device=device),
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

        # 1. Embeddings du contexte (gelés) puis compression entraînable.
        if context_embeds is None:
            with torch.no_grad():
                context_embeds = self.embed_tokens(context_ids)
        compressed = self.compressor(context_embeds)  # [B, Lp (+1), H], grad

        # 2. CE de continuation via le décodeur gelé.
        return self.loss_from_prefix(compressed, continuation_ids, return_logits)
