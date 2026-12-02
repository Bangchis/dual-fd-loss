"""Frozen feature encoders.

Images are passed around in [0, 1], shape (B, 3, H, W).  Resizing and
normalisation happen here, differentiably, using the encoder's own
preprocessing settings (nothing about a specific model is hard-coded).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityEncoder(nn.Module):
    """Features = flattened input. Used by the toy experiments."""

    name = "identity"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1)


class TimmEncoder(nn.Module):
    """Any timm image model, returning its pooled feature vector."""

    def __init__(self, model_name: str, pretrained: bool, input_size: int | None):
        super().__init__()
        import timm
        from timm.data import resolve_model_data_config

        self.name = f"timm:{model_name}"
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        data_cfg = resolve_model_data_config(self.model)
        self.input_size = (input_size, input_size) if input_size else tuple(data_cfg["input_size"][1:])
        self.interpolation = data_cfg["interpolation"]
        self.register_buffer("mean", torch.tensor(data_cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(data_cfg["std"]).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = images.float()
        if tuple(images.shape[-2:]) != self.input_size:
            mode = self.interpolation if self.interpolation in ("bilinear", "bicubic") else "bilinear"
            images = F.interpolate(images, size=self.input_size, mode=mode, antialias=True, align_corners=False)
        return self.model((images - self.mean) / self.std)


def build_encoder(cfg) -> nn.Module:
    """cfg: EncoderConfig. The returned module is frozen and in eval mode."""
    if cfg.name == "identity":
        encoder = IdentityEncoder()
    elif cfg.name.startswith("timm:"):
        encoder = TimmEncoder(cfg.name.removeprefix("timm:"), cfg.pretrained, cfg.input_size)
    else:
        raise ValueError(f"unknown encoder {cfg.name!r}; use 'identity' or 'timm:<model name>'")
    return encoder.requires_grad_(False).eval()
