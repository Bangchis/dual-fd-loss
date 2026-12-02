import torch

from dualfd.projection import Projector
from dualfd.stats import RunningMoments, frechet_distance, gaussian_ot_map, moments, sqrtm_psd

from .conftest import gaussian_samples, random_cov


def test_sqrtm_squares_back():
    cov = random_cov(12, 50.0, seed=1)
    root = sqrtm_psd(cov)
    assert torch.allclose(root @ root, cov, atol=1e-10)


def test_frechet_distance_known_values():
    dim = 8
    eye = torch.eye(dim, dtype=torch.float64)
    zero = torch.zeros(dim, dtype=torch.float64)
    assert abs(frechet_distance(zero, eye, zero, eye)) < 1e-9
    # isotropic Gaussians: |mu1 - mu2|^2 + d * (s1 - s2)^2
    shift = torch.full((dim,), 0.5, dtype=torch.float64)
    expected = dim * 0.25 + dim * (2.0 - 1.0) ** 2
    assert abs(frechet_distance(shift, 4.0 * eye, zero, eye) - expected) < 1e-9


def test_ot_map_transports_covariance():
    src, tgt = random_cov(10, 30.0, seed=2), random_cov(10, 30.0, seed=3)
    T = gaussian_ot_map(src, tgt, eps=1e-12)
    assert torch.allclose(T @ src @ T, tgt, atol=1e-8)
    assert torch.allclose(T, T.T)


def test_running_moments_match_batch_moments():
    x = torch.randn(500, 6)
    running = RunningMoments(6)
    for chunk in x.split(64):
        running.update(chunk)
    mean, cov = moments(x)
    assert torch.allclose(running.mean(), mean, atol=1e-10)
    assert torch.allclose(running.cov(), cov, atol=1e-10)


def test_projector_whitens_real_features():
    dim, k = 16, 6
    mean = torch.randn(dim, dtype=torch.float64)
    cov = random_cov(dim, 100.0, seed=4)
    projector = Projector(mean, cov, mode="pca_whiten", k=k, eps=1e-9)
    x = projector(gaussian_samples(100_000, mean, cov, seed=5))
    m, c = moments(x)
    assert m.abs().max() < 0.03
    assert (c - torch.eye(k, dtype=torch.float64)).abs().max() < 0.03
    assert torch.equal(projector.sigma_real, torch.eye(k, dtype=torch.float64))


def test_projector_moments_agree_with_projected_samples():
    dim = 10
    mean, cov = torch.randn(dim, dtype=torch.float64), random_cov(dim, 20.0, seed=6)
    for mode in ("pca_whiten", "pca", "none"):
        projector = Projector(mean, cov, mode=mode, k=4, eps=1e-9)
        feats = torch.randn(300, dim)
        direct = moments(projector(feats))
        via_moments = projector.project_moments(*moments(feats))
        assert torch.allclose(direct[0], via_moments[0], atol=1e-5)
        assert torch.allclose(direct[1], via_moments[1], atol=1e-5)
