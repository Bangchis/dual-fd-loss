import math

import numpy as np
import torch

from dualfd.losses import DualFDLoss, HermiteMomentMatcher
from dualfd.losses.higher_order import hermite_features
from dualfd.metrics import hermite_moment_errors, sliced_wasserstein
from dualfd.projection import Projector


def skewed_samples(n: int, dim: int, seed: int) -> torch.Tensor:
    """Zero mean, unit variance, independent coordinates, but skewed (shifted exponentials)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.empty(n, dim, dtype=torch.float64).exponential_(1.0, generator=gen) - 1.0


def test_hermite_polynomials_and_normalisation():
    s = torch.linspace(-3, 3, 13, dtype=torch.float64)
    h3, h4 = hermite_features(s, [3, 4])
    assert torch.allclose(h3, (s**3 - 3 * s) / math.sqrt(6))
    assert torch.allclose(h4, (s**4 - 6 * s**2 + 3) / math.sqrt(24))
    # under a standard normal: mean 0, variance 1, mutually uncorrelated (exact, by quadrature)
    nodes, weights = np.polynomial.hermite_e.hermegauss(20)
    nodes, weights = torch.from_numpy(nodes), torch.from_numpy(weights) / math.sqrt(2 * math.pi)
    feats = hermite_features(nodes, [3, 4, 5])
    assert torch.allclose(feats @ weights, torch.zeros(3, dtype=torch.float64), atol=1e-10)
    assert torch.allclose((feats * weights) @ feats.T, torch.eye(3, dtype=torch.float64), atol=1e-10)


def test_matcher_detects_skewness_and_ignores_gaussians():
    dim = 6
    matcher = HermiteMomentMatcher(dim, [3, 4], num_random_directions=32, clip=8.0, ema_decay=0.0, seed=0)
    matcher.set_reference(torch.randn(200_000, dim, dtype=torch.float64))

    matcher.update(torch.randn(200_000, dim, dtype=torch.float64))
    gaussian_err = matcher.metrics()["higher_order/tracked_err_order3"]
    matcher.update(skewed_samples(200_000, dim, seed=1))
    skewed_err = matcher.metrics()["higher_order/tracked_err_order3"]
    assert gaussian_err < 0.02
    assert skewed_err > 10 * gaussian_err


def test_gradient_steps_on_the_loss_reduce_the_discrepancy():
    """Moving samples against the witness gradient shrinks the higher-moment error, with the
    first two moments already matched (so the Fréchet part alone would give no signal)."""
    dim, clip = 4, 4.0
    reference = skewed_samples(50_000, dim, seed=2)
    matcher = HermiteMomentMatcher(dim, [3, 4], num_random_directions=32, clip=clip, ema_decay=0.0, seed=0)
    matcher.set_reference(reference)
    x = torch.randn(5_000, dim, dtype=torch.float64)  # same mean / covariance, no skew

    def error(points):
        return sum(hermite_moment_errors(points, reference, [3, 4], 64, clip, seed=5).values())

    start = error(x)
    for _ in range(100):
        matcher.update(x)
        points = x.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(matcher.loss(points), points)
        x = x - 0.3 * len(x) * grad  # the loss is a mean over samples
    assert torch.isfinite(x).all()
    assert error(x) < 0.5 * start


def test_higher_order_term_is_added_only_after_the_delay():
    dim, delay = 5, 2
    mean, cov = torch.zeros(dim, dtype=torch.float64), torch.eye(dim, dtype=torch.float64)
    projector = Projector(mean, cov, mode="pca_whiten", k=dim, eps=1e-9)

    def frechet_loss():
        return DualFDLoss(projector, critic_lr=0.03, lr_decay_steps=0, max_rel_step=0.05, eig_clip=None,
                          normalize=False, normalize_eps=0.01)

    plain, combined = frechet_loss(), frechet_loss()
    matcher = HermiteMomentMatcher(dim, [3, 4], num_random_directions=16, clip=5.0, ema_decay=0.9, seed=0)
    matcher.set_reference(skewed_samples(50_000, dim, seed=3))
    combined.add_higher_order(matcher, weight=0.7, start_after_updates=delay)

    feats = torch.randn(64, dim) * 1.5 + 0.3
    for update in range(1, 5):
        plain.update(feats)
        combined.update(feats)
        extra = combined(feats) - plain(feats)
        expected = 0.7 * matcher.loss(projector(feats)) if update > delay else torch.tensor(0.0)
        assert torch.allclose(extra, expected.to(extra.dtype), atol=1e-6)
    assert abs(expected.item()) > 1e-4  # the term is not trivially zero
    assert "higher_order/tracked_err_order3" in combined.metrics()


def test_sliced_wasserstein_sees_what_frechet_cannot():
    """Gaussian vs skewed samples with identical mean and covariance."""
    dim = 4
    gaussian = torch.randn(20_000, dim, dtype=torch.float64)
    other_gaussian = torch.randn(20_000, dim, dtype=torch.float64)
    skewed = skewed_samples(20_000, dim, seed=4)
    same = sliced_wasserstein(gaussian, other_gaussian, 64, seed=0)
    different = sliced_wasserstein(gaussian, skewed, 64, seed=0)
    assert different > 5 * same
