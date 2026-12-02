import contextlib

import torch
import torch.nn as nn

from dualfd.generators.base import Generator
from dualfd.staged import backward_through_generator, forward_no_grad, vjp


class TinyGenerator(Generator):
    """Trainable ``generate`` and a frozen, non-trivial ``decode``."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 12))
        self.decoder = nn.Sequential(nn.Linear(12, 20), nn.Tanh(), nn.Linear(20, 9)).requires_grad_(False)

    def sample_noise(self, batch_size, device, generator=None):
        return torch.randn(batch_size, 5, generator=generator).to(device)

    def generate(self, noise, cond):
        return self.net(noise) + (0 if cond is None else cond["shift"])

    def decode(self, latents):
        return self.decoder(latents)


def test_staged_gradient_equals_end_to_end_gradient():
    generator = TinyGenerator()
    encoder = nn.Sequential(nn.Linear(9, 14), nn.Tanh(), nn.Linear(14, 7)).requires_grad_(False)
    noise = torch.randn(10, 5)
    cond = {"shift": torch.randn(10, 12)}
    weight = torch.randn(7)

    def loss_fn(feats):  # any differentiable function of the features, coupling the samples
        return (feats @ weight).pow(2).mean() + feats.mean(0).pow(2).sum()

    # reference: ordinary end-to-end backward
    generator.zero_grad()
    loss_fn(encoder(generator.decode(generator.generate(noise, cond)))).backward()
    expected = [p.grad.clone() for p in generator.trainable_parameters()]

    # staged, with chunk sizes that do not divide the batch
    generator.zero_grad()
    autocast = contextlib.nullcontext
    latents, outputs, feats = forward_no_grad(generator, encoder, noise, cond, 3, 4, 3, autocast)
    feats_in = feats.clone().requires_grad_(True)
    (feat_grad,) = torch.autograd.grad(loss_fn(feats_in), feats_in)
    output_grad = vjp(encoder, outputs, feat_grad, 3, autocast)
    latent_grad = vjp(generator.decode, latents, output_grad, 4, autocast)
    backward_through_generator(generator, noise, cond, latent_grad, 3, autocast)

    for got, want in zip((p.grad for p in generator.trainable_parameters()), expected):
        assert torch.allclose(got, want, atol=1e-6)


def test_vjp_through_identity_returns_cotangent():
    x, v = torch.randn(6, 4), torch.randn(6, 4)
    assert torch.equal(vjp(lambda t: t, x, v, 4, contextlib.nullcontext), v)
