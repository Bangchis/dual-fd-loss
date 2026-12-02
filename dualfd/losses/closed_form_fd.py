"""Baseline: Fréchet loss with EMA statistics and the closed-form transport map.

This is the FD-loss recipe (Yang et al., 2026: population statistics tracked by
an exponential moving average, gradients from the current batch only), written
in the same per-sample form as the dual loss so the two can be compared
like for like.  Optional shrinkage of the generated covariance towards the real
one regularises the map when the generated statistics are poorly estimated.
"""
from __future__ import annotations

import torch

from ..projection import Projector
from ..stats import gaussian_ot_map, moments
from .base import DistributionLoss


class ClosedFormFDLoss(DistributionLoss):
    def __init__(
        self,
        projector: Projector,
        ema_decay: float,
        shrinkage: float,
        solve_every: int,
        eps: float,
        normalize: bool,
        normalize_eps: float,
    ):
        super().__init__(projector, normalize, normalize_eps)
        if not 0 <= shrinkage <= 1:
            raise ValueError("shrinkage must be in [0, 1]")
        k = projector.dim
        self.ema_decay = ema_decay
        self.shrinkage = shrinkage
        self.solve_every = max(int(solve_every), 1)
        self.eps = eps
        self.register_buffer("mean", torch.zeros(k, dtype=torch.float64))
        self.register_buffer("second", torch.zeros(k, k, dtype=torch.float64))
        self.register_buffer("transport", torch.eye(k, dtype=torch.float64))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def warm_start(self, feats: torch.Tensor, batch_size: int) -> None:
        x = self.projector(feats.detach())
        if self.higher_order is not None:
            self.higher_order.update(x)
        mean, cov = moments(x)
        self.mean.copy_(mean)
        self.second.copy_(cov + torch.outer(mean, mean))
        self.num_updates.fill_(1)
        self._solve()

    def _update(self, x: torch.Tensor) -> None:
        mean, second = x.mean(0), x.T @ x / x.shape[0]
        decay = self.ema_decay if self.num_updates.item() > 0 else 0.0
        self.mean.mul_(decay).add_((1 - decay) * mean)
        self.second.mul_(decay).add_((1 - decay) * second)
        if self.num_updates.item() % self.solve_every == 0:
            self._solve()
        self.num_updates += 1

    def _solve(self) -> None:
        sigma_real = self.projector.sigma_real
        cov = self.second - torch.outer(self.mean, self.mean)
        cov = (1 - self.shrinkage) * cov + self.shrinkage * sigma_real
        self.transport.copy_(gaussian_ot_map(cov, sigma_real, self.eps))

    def _targets(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) @ self.transport

    def metrics(self) -> dict[str, float]:
        eigvals = torch.linalg.eigvalsh(self.transport)
        return {
            "transport/eig_min": eigvals.min().item(),
            "transport/eig_max": eigvals.max().item(),
            **super().metrics(),
        }
