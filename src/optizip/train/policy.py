"""Which parameters are trainable, and with which learning rates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainablePolicy:
    train_prefix: bool = True
    train_lora: bool = False

    def apply(self, model) -> list:
        """Set ``requires_grad`` on the model and return trainable parameters."""
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)

        if getattr(model, "compressor", None) is not None:
            for parameter in model.compressor.parameters():
                parameter.requires_grad_(self.train_prefix)

        for name, parameter in model.backbone.named_parameters():
            if "lora_" in name:
                parameter.requires_grad_(self.train_lora)

        if not self.train_lora:
            model.assert_backbone_frozen()
        return [parameter for parameter in model.parameters() if parameter.requires_grad]

    def param_groups(
        self,
        model,
        *,
        lr_prefix: float,
        lr_projector: float | None,
        lr_separator: float | None,
        lr_lora: float,
        weight_decay: float,
    ) -> list[dict]:
        """Build AdamW parameter groups, skipping empty ones."""
        lr_projector = lr_prefix if lr_projector is None else lr_projector
        lr_separator = lr_prefix if lr_separator is None else lr_separator

        encoder = list(model.compressor.encoder.parameters())
        projector = (
            list(model.compressor.projector.parameters())
            if model.compressor.projector is not None
            else []
        )
        separator = (
            [model.compressor.separator]
            if getattr(model.compressor, "separator", None) is not None
            else []
        )
        lora = [
            parameter
            for name, parameter in model.backbone.named_parameters()
            if "lora_" in name
        ]

        groups = []
        for parameters, lr in (
            (encoder, lr_prefix),
            (projector, lr_projector),
            (separator, lr_separator),
            (lora, lr_lora),
        ):
            trainable = [p for p in parameters if p.requires_grad]
            if trainable:
                groups.append(
                    {"params": trainable, "lr": lr, "weight_decay": weight_decay}
                )
        if not groups:
            raise RuntimeError("no trainable parameters")
        return groups
