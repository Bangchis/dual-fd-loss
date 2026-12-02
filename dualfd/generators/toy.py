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


TOY_TARGETS = ("mixture", "manifold")


def toy_target_samples(num: int, dim: int, seed: int, kind: str = "mixture") -> torch.Tensor:
    """Samples from a fixed synthetic target distribution in ``dim`` dimensions.

    "mixture":  four correlated Gaussians (full-dimensional, multi-modal).
    "manifold": a 3-dimensional non-Gaussian latent pushed through a fixed smooth
                non-linear map into ``dim`` dimensions, plus a little noise. The data
                lie close to a low-dimensional curved surface, and their projections
                are skewed and heavy- or light-tailed.
    """
    gen = torch.Generator().manual_seed(seed)
    if kind == "mixture":
        num_modes = 4
        centres = 2.0 * torch.randn(num_modes, dim, generator=gen)
        factors = torch.randn(num_modes, dim, dim, generator=gen) / dim**0.5
        modes = torch.randint(num_modes, (num,), generator=gen)
        noise = torch.randn(num, dim, generator=gen)
        return centres[modes] + torch.einsum("nij,nj->ni", factors[modes], noise)
    if kind == "manifold":
        latent_dim, noise_std = 3, 0.05
        embed = torch.randn(3 * latent_dim, dim, generator=gen) / latent_dim**0.5
        # a skewed, bimodal latent: exponential in one coordinate, two clusters in another
        latent = torch.randn(num, latent_dim, generator=gen)
        latent[:, 0] = torch.empty(num).exponential_(1.0, generator=gen) - 1.0
        latent[:, 1] = 0.5 * latent[:, 1] + (torch.randint(2, (num,), generator=gen) * 2 - 1) * 1.5
        curved = torch.cat([latent, torch.sin(2 * latent), latent**2 - 1], dim=1)
        return curved @ embed + noise_std * torch.randn(num, dim, generator=gen)
    raise ValueError(f"toy target must be one of {TOY_TARGETS}, got {kind!r}")
