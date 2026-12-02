import pytest
import torch


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def random_cov(dim: int, cond: float, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
    eig = torch.exp(torch.linspace(0, torch.log(torch.tensor(cond)).item(), dim, dtype=torch.float64))
    return (q * (eig / eig.mean())) @ q.T


def gaussian_samples(n: int, mean: torch.Tensor, cov: torch.Tensor, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, mean.numel(), generator=gen, dtype=torch.float64)
    return (mean + noise @ torch.linalg.cholesky(cov).T).float()
