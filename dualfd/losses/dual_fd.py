"""Fréchet loss in dual form: a quadratic critic learned from minibatches.

With generated features P and real features Q (real mean 0, covariance S_r in
the working space), the Fréchet distance is the 2-Wasserstein dual restricted
to quadratic potentials  phi(x) = 0.5 x^T A x + b^T x :

    FD = E_P|x|^2 + E_Q|y|^2 - 2 min_{A,b} [ E_P phi(x) + E_Q phi*(y) ],
    phi*(y) = 0.5 (y - b)^T A^{-1} (y - b).

The critic (A, b) is the transport map  x -> A x + b.  It is updated with one
small preconditioned step per batch (m, M: first and second moments of the batch),

    A <- A - lr/2 * (A M A - (S_r + b b^T)),      b <- b - lr * (b + A m),

whose fixed point is the exact Gaussian optimal-transport map
(A Sigma_g A = S_r).  Before the trust region is applied the step is linear in the
batch moments, so its expectation is the full-population step whatever the
batch size.  No eigendecomposition is
needed per step.  The updates are deliberately inexact; two regularisers keep
them stable:

  * a trust region: one step changes A by at most ``max_rel_step`` (Frobenius);
  * optional ``eig_clip``: eigenvalues of A are kept in [1/c, c]. This bounds how
    strongly the critic may stretch or shrink features and is only meaningful
    with ``projection.mode = pca_whiten`` (where "no change" is A = I).
"""
from __future__ import annotations

import torch

from ..projection import Projector
from ..stats import symmetrize
from .base import DistributionLoss

_MAX_HALVINGS = 30


class DualFDLoss(DistributionLoss):
    def __init__(
        self,
        projector: Projector,
        critic_lr: float,
        lr_decay_steps: int,
        max_rel_step: float,
        eig_clip: float | None,
        normalize: bool,
        normalize_eps: float,
    ):
        super().__init__(projector, normalize, normalize_eps)
        k = projector.dim
        self.critic_lr = critic_lr
        self.lr_decay_steps = lr_decay_steps
        self.max_rel_step = max_rel_step
        self.eig_clip = eig_clip
        self.register_buffer("A", torch.eye(k, dtype=torch.float64))
        self.register_buffer("b", torch.zeros(k, dtype=torch.float64))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("num_clipped_steps", torch.zeros((), dtype=torch.long))

    def _lr(self) -> float:
        if self.lr_decay_steps <= 0:
            return self.critic_lr
        return self.critic_lr / (1 + self.num_updates.item() / self.lr_decay_steps)

    def _update(self, x: torch.Tensor) -> None:
        self.num_updates += 1
        lr = self._lr()
        mean = x.mean(0)
        second = x.T @ x / x.shape[0]
        target = self.projector.sigma_real + torch.outer(self.b, self.b)

        step = lr * 0.5 * (self.A @ second @ self.A - target)
        limit = self.max_rel_step * self.A.norm()
        if step.norm() > limit:
            step = step * (limit / step.norm())
            self.num_clipped_steps += 1

        new_A = symmetrize(self.A - step)
        for _ in range(_MAX_HALVINGS):  # keep A positive definite
            if torch.linalg.cholesky_ex(new_A).info.item() == 0:
                break
            step = step / 2
            new_A = symmetrize(self.A - step)
        else:
            new_A = self.A.clone()  # give up on this batch rather than corrupt the critic

        if self.eig_clip is not None:
            eigvals, eigvecs = torch.linalg.eigh(new_A)
            new_A = (eigvecs * eigvals.clamp(1 / self.eig_clip, self.eig_clip)) @ eigvecs.T

        self.A.copy_(new_A)
        self.b.sub_(lr * (self.b + self.A @ mean))

    def _targets(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.A + self.b

    def metrics(self) -> dict[str, float]:
        eigvals = torch.linalg.eigvalsh(self.A)
        return {
            "critic/eig_min": eigvals.min().item(),
            "critic/eig_max": eigvals.max().item(),
            "critic/b_norm": self.b.norm().item(),
            "critic/clipped_step_frac": self.num_clipped_steps.item() / max(self.num_updates.item(), 1),
            **super().metrics(),
        }
