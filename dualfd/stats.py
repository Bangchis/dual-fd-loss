"""Gaussian statistics: moments, Fréchet distance, Gaussian optimal-transport map.

All linear algebra here runs in float64; feature dimensions are small (<= a few
thousand), so this is cheap compared with a generator step.
"""
from __future__ import annotations

from pathlib import Path

import torch


def symmetrize(S: torch.Tensor) -> torch.Tensor:
    return (S + S.transpose(-1, -2)) / 2


def sqrtm_psd(S: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Symmetric square root of a positive semi-definite matrix."""
    w, V = torch.linalg.eigh(symmetrize(S))
    return (V * w.clamp_min(eps).sqrt()) @ V.T


def inv_sqrtm_psd(S: torch.Tensor, eps: float) -> torch.Tensor:
    """Symmetric inverse square root; eigenvalues are floored at ``eps``."""
    w, V = torch.linalg.eigh(symmetrize(S))
    return (V * w.clamp_min(eps).rsqrt()) @ V.T


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """Squared Fréchet (2-Wasserstein) distance between N(mu1, sigma1) and N(mu2, sigma2)."""
    mu1, mu2 = mu1.double(), mu2.double()
    sigma1, sigma2 = sigma1.double(), sigma2.double()
    root2 = sqrtm_psd(sigma2)
    cross = torch.linalg.eigvalsh(symmetrize(root2 @ sigma1 @ root2)).clamp_min(0).sqrt().sum()
    return float((mu1 - mu2).pow(2).sum() + sigma1.trace() + sigma2.trace() - 2 * cross)


def gaussian_ot_map(sigma_src: torch.Tensor, sigma_tgt: torch.Tensor, eps: float) -> torch.Tensor:
    """Matrix T with T @ sigma_src @ T = sigma_tgt (optimal map between centred Gaussians)."""
    sigma_src, sigma_tgt = sigma_src.double(), sigma_tgt.double()
    root = sqrtm_psd(sigma_src, eps)
    inv_root = inv_sqrtm_psd(sigma_src, eps)
    return symmetrize(inv_root @ sqrtm_psd(root @ sigma_tgt @ root) @ inv_root)


def moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and (biased) covariance of the rows of ``x``, in float64."""
    x = x.double()
    mean = x.mean(0)
    return mean, x.T @ x / x.shape[0] - torch.outer(mean, mean)


class RunningMoments:
    """Exact first/second moments accumulated over many batches."""

    def __init__(self, dim: int):
        self.n = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.outer = torch.zeros(dim, dim, dtype=torch.float64)

    def update(self, x: torch.Tensor) -> None:
        x = x.detach().double().cpu()
        self.n += x.shape[0]
        self.sum += x.sum(0)
        self.outer += x.T @ x

    def mean(self) -> torch.Tensor:
        return self.sum / self.n

    def cov(self) -> torch.Tensor:
        mean = self.mean()
        return self.outer / self.n - torch.outer(mean, mean)


def save_stats(path: str | Path, mu: torch.Tensor, sigma: torch.Tensor, n: int, encoder: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mu": mu.double().cpu(), "sigma": sigma.double().cpu(), "n": n, "encoder": encoder}, path)


def load_stats(path: str | Path) -> dict:
    stats = torch.load(path, map_location="cpu", weights_only=True)
    missing = {"mu", "sigma"} - set(stats)
    if missing:
        raise KeyError(f"{path} is not a statistics file (missing {sorted(missing)})")
    return stats
