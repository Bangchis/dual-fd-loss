"""Sample-based evaluation metrics that see more than two moments.

Both compare two sets of points (generated vs reference, in the working space)
along random directions that are NOT the ones used for training.
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch

from .losses.higher_order import hermite_features, unit_directions


def _subsample(x: torch.Tensor, num: int, seed: int) -> torch.Tensor:
    if x.shape[0] <= num:
        return x
    index = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(seed))[:num]
    return x[index]


def sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, num_projections: int, seed: int) -> float:
    """Sliced 2-Wasserstein distance (sensitive to the whole distribution, not only two moments)."""
    n = min(x.shape[0], y.shape[0])
    x, y = _subsample(x.double().cpu(), n, seed), _subsample(y.double().cpu(), n, seed + 1)
    directions = unit_directions(num_projections, x.shape[1], seed)
    px, py = (x @ directions.T).sort(0).values, (y @ directions.T).sort(0).values
    return (px - py).pow(2).mean().sqrt().item()


def hermite_moment_errors(
    x: torch.Tensor, y: torch.Tensor, orders: Sequence[int], num_directions: int, clip: float, seed: int
) -> Dict[int, float]:
    """RMS over random directions of |E_x h_n - E_y h_n| for each order n."""
    directions = unit_directions(num_directions, x.shape[1], seed)

    def expectations(points: torch.Tensor) -> torch.Tensor:
        projections = (points.double().cpu() @ directions.T).clamp(-clip, clip)
        return hermite_features(projections, orders).mean(1)

    rms = (expectations(x) - expectations(y)).pow(2).mean(1).sqrt()
    return {n: rms[i].item() for i, n in enumerate(orders)}
