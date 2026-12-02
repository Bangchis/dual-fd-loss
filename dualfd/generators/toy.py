"""A tiny MLP generator and a synthetic target distribution, for CPU experiments."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .base import Cond, Generator


class ToyGenerator(Generator):
    """noise -> MLP -> data vector. ``decode`` is the identity."""

    def __init__(self, cfg):
        super().__init__()
        self.noise_dim = cfg.noise_dim
        dims = [cfg.noise_dim] + [cfg.hidden_dim] * (cfg.num_layers - 1) + [cfg.data_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def sample_noise(self, batch_size: int, device, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return torch.randn(batch_size, self.noise_dim, generator=generator).to(device)

    def generate(self, noise: torch.Tensor, cond: Cond) -> torch.Tensor:
        return self.net(noise)


def toy_target_samples(num: int, dim: int, seed: int, num_modes: int = 4) -> torch.Tensor:
    """Samples from a fixed mixture of correlated Gaussians (non-Gaussian overall)."""
    gen = torch.Generator().manual_seed(seed)
    centres = 2.0 * torch.randn(num_modes, dim, generator=gen)
    factors = torch.randn(num_modes, dim, dim, generator=gen) / dim**0.5
    modes = torch.randint(num_modes, (num,), generator=gen)
    noise = torch.randn(num, dim, generator=gen)
    return centres[modes] + torch.einsum("nij,nj->ni", factors[modes], noise)
