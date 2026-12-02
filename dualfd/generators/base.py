"""Generator interface used by the trainer.

A generator is split in two parts so that their backward graphs never have to
be in memory at the same time:

    generate(noise, cond) -> latents     trainable (receives gradients)
    decode(latents)       -> outputs     frozen (images in [0, 1], or raw vectors)

Pixel-space or toy generators simply use an identity ``decode``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

Cond = Optional[Dict[str, torch.Tensor]]


def slice_cond(cond: Cond, index) -> Cond:
    """Select a sub-batch of a conditioning dictionary."""
    return None if cond is None else {key: value[index] for key, value in cond.items()}


class Generator(nn.Module):
    def sample_noise(self, batch_size: int, device, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        raise NotImplementedError

    def encode_prompts(self, prompts: Optional[List[str]]) -> Cond:
        """Turn text prompts into conditioning tensors (no gradient). None for unconditional models."""
        return None

    def generate(self, noise: torch.Tensor, cond: Cond) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise KeyError(f"unexpected keys in checkpoint: {unexpected[:5]}")
