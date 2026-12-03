"""Common interface of the feature-distribution losses.

Both losses in this package have the same shape:

    update(feats)   accumulate information about the generated distribution
                    (no gradient);
    forward(feats)  per-sample regression  0.5 * |x - sg(target(x))|^2,  where
                    x is the projected feature and target(x) is where that
                    sample should move so that the generated distribution
                    matches the real one.

For the Fréchet distance the target is the Gaussian optimal-transport image of
x. The gradient of this loss w.r.t. the features is exactly one half of the
gradient of the Fréchet distance (see tests/test_losses.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from typing import Optional

from ..projection import Projector
from ..stats import frechet_distance, moments
from .higher_order import HermiteMomentMatcher


class DistributionLoss(nn.Module):
    def __init__(self, projector: Projector, normalize: bool, normalize_eps: float):
        super().__init__()
        self.projector = projector
        self.normalize = normalize
        self.normalize_eps = normalize_eps
        self.higher_order: Optional[HermiteMomentMatcher] = None
        self.higher_order_weight = 0.0
        self.higher_order_start = 0

    def add_higher_order(self, matcher: HermiteMomentMatcher, weight: float, start_after_updates: int) -> None:
        """Add a term matching moments of order >= 3 on top of the Fréchet part."""
        self.higher_order = matcher
        self.higher_order_weight = weight
        self.higher_order_start = start_after_updates

    # ------------------------------------------------------------------ API
    @torch.no_grad()
    def update(self, feats: torch.Tensor) -> None:
        """Feed a batch of generated features (any batch size, no gradient)."""
        x = self.projector(feats.detach()).double()
        self._update(x)
        if self.higher_order is not None:
            self.higher_order.update(x)

    @torch.no_grad()
    def warm_start(self, feats: torch.Tensor, batch_size: int) -> None:
        """Initialise from a population of generated features."""
        for chunk in feats.split(batch_size):
            self.update(chunk)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = self.projector(feats)
        target = self._targets(x.detach().double()).to(x.dtype)
        loss = 0.5 * (x - target).pow(2).sum(-1).mean()
        if self.normalize:
            loss = loss / (loss.detach() + self.normalize_eps)
        if self.higher_order is not None and self.higher_order.num_updates.item() > self.higher_order_start:
            loss = loss + self.higher_order_weight * self.higher_order.loss(x)
        return loss

    @torch.no_grad()
    def working_fd(self, feats: torch.Tensor) -> float:
        """Fréchet distance to the real statistics in the working space (for logging)."""
        return self.working_fd_of_points(self.projector(feats))

    @torch.no_grad()
    def working_fd_of_points(self, x: torch.Tensor) -> float:
        """Same, for points that are already in the working space."""
        mean, cov = moments(x)
        zero = torch.zeros_like(mean)
        return frechet_distance(mean, cov, zero, self.projector.sigma_real.to(cov.device))

    def metrics(self) -> dict[str, float]:
        return {} if self.higher_order is None else self.higher_order.metrics()

    # ------------------------------------------------------------ to override
    def _update(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def _targets(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
