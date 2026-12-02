"""Projection of encoder features into the space where the loss is computed."""
from __future__ import annotations

import torch
import torch.nn as nn

from .stats import symmetrize

MODES = ("pca_whiten", "pca", "none")


class Projector(nn.Module):
    """Centres features on the real mean and (optionally) projects them.

    mode = "pca_whiten": keep the top-k principal directions of the real covariance
                         and rescale them to unit variance. Real statistics become
                         (0, I).
    mode = "pca":        keep the top-k principal directions, no rescaling.
    mode = "none":       centre only (k is ignored).

    ``sigma_real`` (buffer) is the real covariance in the working space; the real
    mean there is always zero.
    """

    def __init__(self, mu_real: torch.Tensor, sigma_real: torch.Tensor, mode: str, k: int, eps: float):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"projection mode must be one of {MODES}, got {mode!r}")
        mu_real, sigma_real = mu_real.double(), symmetrize(sigma_real.double())
        dim = mu_real.numel()
        self.mode = mode
        self.register_buffer("mu_raw", mu_real.float())

        if mode == "none":
            self.dim = dim
            self.register_buffer("basis", None)
            self.register_buffer("sigma_real", sigma_real)
            return

        if not 0 < k <= dim:
            raise ValueError(f"k must be in [1, {dim}], got {k}")
        eigvals, eigvecs = torch.linalg.eigh(sigma_real)
        eigvals, eigvecs = eigvals.flip(0)[:k].clamp_min(eps), eigvecs.flip(1)[:, :k]
        if mode == "pca_whiten":
            basis, sigma_work = eigvecs / eigvals.sqrt(), torch.eye(k, dtype=torch.float64)
        else:
            basis, sigma_work = eigvecs, torch.diag(eigvals)
        self.dim = k
        self.register_buffer("basis", basis.float())
        self.register_buffer("sigma_real", sigma_work)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.float() - self.mu_raw
        return x if self.basis is None else x @ self.basis

    def project_moments(self, mean: torch.Tensor, cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and covariance of raw features -> mean and covariance in the working space."""
        mean = mean.double() - self.mu_raw.double().to(mean.device)
        cov = cov.double()
        if self.basis is None:
            return mean, cov
        basis = self.basis.double().to(mean.device)
        return mean @ basis, basis.T @ cov @ basis
