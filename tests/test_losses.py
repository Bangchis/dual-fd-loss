import pytest
import torch

from dualfd.losses import ClosedFormFDLoss, DualFDLoss
from dualfd.projection import Projector
from dualfd.stats import frechet_distance, gaussian_ot_map, symmetrize

from .conftest import gaussian_samples, random_cov

DIM = 24


def make_problem(mode: str, k: int = DIM):
    mu_r, sig_r = 0.5 * torch.randn(DIM, dtype=torch.float64), random_cov(DIM, 20.0, seed=1)
    mu_g, sig_g = 0.5 * torch.randn(DIM, dtype=torch.float64), random_cov(DIM, 20.0, seed=2)
    projector = Projector(mu_r, sig_r, mode=mode, k=k, eps=1e-9)
    return projector, (mu_g, sig_g)


def dual(projector, **overrides):
    kwargs = dict(critic_lr=0.03, lr_decay_steps=0, max_rel_step=0.05, eig_clip=None,
                  normalize=False, normalize_eps=0.01)
    kwargs.update(overrides)
    return DualFDLoss(projector, **kwargs)


def closed_form(projector, **overrides):
    kwargs = dict(ema_decay=0.999, shrinkage=0.0, solve_every=1, eps=1e-9, normalize=False, normalize_eps=0.01)
    kwargs.update(overrides)
    return ClosedFormFDLoss(projector, **kwargs)


def test_loss_gradient_is_half_the_fd_gradient():
    """With statistics taken from the batch itself, d loss / d features = 0.5 * d FD / d features."""
    projector, (mu_g, sig_g) = make_problem("none")
    feats = gaussian_samples(4096, mu_g, sig_g, seed=3).double().requires_grad_(True)

    loss_fn = closed_form(projector, ema_decay=0.0, eps=1e-12)
    loss_fn.update(feats)
    (loss_grad,) = torch.autograd.grad(loss_fn(feats), feats)

    x = feats - projector.mu_raw.double()
    mean = x.mean(0)
    cov = x.T @ x / x.shape[0] - torch.outer(mean, mean)
    real = projector.sigma_real
    w, V = torch.linalg.eigh(real)
    root = (V * w.sqrt()) @ V.T
    cross = torch.linalg.eigvalsh(symmetrize(root @ cov @ root)).clamp_min(0).sqrt().sum()
    fd = mean.pow(2).sum() + cov.trace() + real.trace() - 2 * cross
    (fd_grad,) = torch.autograd.grad(fd, feats)

    assert torch.allclose(loss_grad, 0.5 * fd_grad, rtol=1e-3, atol=1e-7)


@pytest.mark.parametrize("mode", ["pca_whiten", "none"])
def test_dual_critic_converges_to_the_closed_form_map(mode):
    projector, (mu_g, sig_g) = make_problem(mode)
    critic = dual(projector, lr_decay_steps=500)
    for step in range(4000):
        critic.update(gaussian_samples(16, mu_g, sig_g, seed=100 + step))

    work_mean, work_cov = projector.project_moments(mu_g, sig_g)
    T = gaussian_ot_map(work_cov, projector.sigma_real, eps=1e-12)
    rel_err = (critic.A - T).norm() / T.norm()
    assert rel_err < 0.15
    assert (critic.b + critic.A @ work_mean).norm() / max(work_mean.norm(), 1e-6) < 0.25
    assert torch.linalg.eigvalsh(critic.A).min() > 0


def test_dual_critic_reduces_fd_when_applied_to_samples():
    projector, (mu_g, sig_g) = make_problem("pca_whiten")
    critic = dual(projector)
    for step in range(3000):
        critic.update(gaussian_samples(16, mu_g, sig_g, seed=200 + step))
    x = projector(gaussian_samples(20_000, mu_g, sig_g, seed=7)).double()
    zero, real = torch.zeros(DIM, dtype=torch.float64), projector.sigma_real

    def fd_of(points):
        mean = points.mean(0)
        return frechet_distance(mean, points.T @ points / len(points) - torch.outer(mean, mean), zero, real)

    before, after = fd_of(x), fd_of(x @ critic.A + critic.b)
    assert after < 0.05 * before


def test_dual_critic_survives_extreme_batches():
    """A far-off, low-rank batch must not make A indefinite or non-finite."""
    projector, _ = make_problem("pca_whiten")
    critic = dual(projector, critic_lr=0.5)
    for step in range(200):
        critic.update(1e3 * torch.randn(4, DIM))
    assert torch.isfinite(critic.A).all() and torch.isfinite(critic.b).all()
    assert torch.linalg.eigvalsh(critic.A).min() > 0


def test_eig_clip_bounds_the_critic():
    projector, (mu_g, sig_g) = make_problem("pca_whiten")
    critic = dual(projector, eig_clip=2.0)
    for step in range(500):
        critic.update(gaussian_samples(16, mu_g, sig_g, seed=300 + step))
    eigvals = torch.linalg.eigvalsh(critic.A)
    assert eigvals.min() >= 0.5 - 1e-9 and eigvals.max() <= 2.0 + 1e-9


def test_initial_critic_gives_zero_gradient():
    projector, (mu_g, sig_g) = make_problem("pca_whiten")
    feats = gaussian_samples(32, mu_g, sig_g, seed=8).requires_grad_(True)
    (grad,) = torch.autograd.grad(dual(projector)(feats), feats)
    assert grad.abs().max() == 0


def test_closed_form_shrinkage_one_only_matches_the_mean():
    """Full shrinkage replaces the generated covariance by the real one: the map is the identity."""
    projector, (mu_g, sig_g) = make_problem("pca_whiten")
    loss_fn = closed_form(projector, shrinkage=1.0)
    loss_fn.warm_start(gaussian_samples(5000, mu_g, sig_g, seed=9), batch_size=512)
    assert torch.allclose(loss_fn.transport, torch.eye(DIM, dtype=torch.float64), atol=1e-6)


def test_state_dict_round_trip():
    projector, (mu_g, sig_g) = make_problem("pca_whiten")
    for build in (dual, closed_form):
        a, b = build(projector), build(projector)
        for step in range(20):
            a.update(gaussian_samples(16, mu_g, sig_g, seed=400 + step))
        b.load_state_dict(a.state_dict())
        feats = gaussian_samples(8, mu_g, sig_g, seed=10)
        assert torch.allclose(a(feats), b(feats))
