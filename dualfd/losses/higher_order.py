"""Matching moments beyond the second one, cheaply.

The Fréchet distance only sees the mean and the covariance.  Storing full
third / fourth moment tensors costs k^3 / k^4 numbers, so instead the features
are projected onto K unit directions u_j and, on every 1-D projection
s = u_j^T x, the expectation of a few normalised Hermite polynomials

    h_n(s) = He_n(s) / sqrt(n!),        He_3 = s^3 - 3 s,   He_4 = s^4 - 6 s^2 + 3,  ...

is matched to its value on the reference features.  Each such expectation is
one scalar (a slice  <E[x^{(x) n}], u^{(x) n}>  of the full moment tensor), so
it can be tracked with an exponential moving average and works with small
batches.  For a standard normal projection every h_n (n >= 1) has mean 0 and
variance 1, so in a whitened space these numbers measure exactly what the
Fréchet distance cannot see: the departure from a Gaussian.

The loss is the "witness" form of  0.5 * mean_j sum_n (gen_nj - ref_nj)^2 :

    loss(x) = mean_{i, j} sum_n  sg(gen_nj - ref_nj) * h_n(u_j^T x_i),

whose gradient moves each sample so as to shrink the tracked discrepancies.
Projections are clamped to [-clip, clip] before the polynomials so that a few
far-away samples cannot dominate (polynomials of degree 3-4 are heavy-tailed).
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn as nn


def hermite_features(s: torch.Tensor, orders: Sequence[int]) -> torch.Tensor:
    """Normalised probabilists' Hermite polynomials. s: (...,) -> (len(orders), ...)."""
    previous, current = torch.ones_like(s), s  # He_0, He_1
    values = {0: previous, 1: current}
    for n in range(1, max(orders)):
        previous, current = current, s * current - n * previous  # He_{n+1} = s He_n - n He_{n-1}
        values[n + 1] = current
    return torch.stack([values[n] / math.sqrt(math.factorial(n)) for n in orders])


def unit_directions(num: int, dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    directions = torch.randn(num, dim, generator=gen, dtype=torch.float64)
    return directions / directions.norm(dim=1, keepdim=True)


class HermiteMomentMatcher(nn.Module):
    def __init__(
        self,
        dim: int,
        orders: Sequence[int],
        num_random_directions: int,
        clip: float,
        ema_decay: float,
        seed: int,
    ):
        super().__init__()
        if min(orders) < 3:
            raise ValueError("higher-order moments start at order 3 (orders 1-2 are the Fréchet part)")
        self.orders = list(orders)
        self.clip = clip
        self.ema_decay = ema_decay
        # the coordinate axes of the working space (principal directions) plus random directions
        directions = torch.cat([torch.eye(dim, dtype=torch.float64), unit_directions(num_random_directions, dim, seed)])
        shape = (len(self.orders), directions.shape[0])
        self.register_buffer("directions", directions)
        self.register_buffer("reference", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("generated", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, dim) -> (orders, N, K)."""
        projections = (x @ self.directions.to(x.dtype).T).clamp(-self.clip, self.clip)
        return hermite_features(projections, self.orders)

    @torch.no_grad()
    def set_reference(self, x_reference: torch.Tensor) -> None:
        """x_reference: reference features already in the working space."""
        self.reference.copy_(self._features(x_reference.double()).mean(1))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch = self._features(x.double()).mean(1)
        decay = self.ema_decay if self.num_updates.item() > 0 else 0.0
        self.generated.mul_(decay).add_((1 - decay) * batch)
        self.num_updates += 1

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        delta = (self.generated - self.reference).to(x.dtype)  # (orders, K), constant
        return (delta[:, None, :] * self._features(x)).sum(0).mean()

    def metrics(self) -> Dict[str, float]:
        rms = (self.generated - self.reference).pow(2).mean(1).sqrt()
        return {f"higher_order/tracked_err_order{n}": rms[i].item() for i, n in enumerate(self.orders)}
