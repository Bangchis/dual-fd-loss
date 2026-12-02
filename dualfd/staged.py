"""Staged backward pass.

The loss is  L(encoder(decode(generate(noise)))).  Back-propagating it in one
go keeps the graphs of the generator, the decoder and the encoder in memory
together.  Here the chain rule is applied one stage at a time, in chunks:

    1. forward everything without gradient, keep latents / outputs / features;
    2. d L / d features           (closed form through the loss, no network);
    3. d L / d outputs            (vector-Jacobian product through the encoder);
    4. d L / d latents            (vector-Jacobian product through the decoder);
    5. re-run the generator with gradient and back-propagate (latents * dL/dlatents).

Peak memory is one chunk of the heaviest single stage.  The result equals the
end-to-end gradient (tests/test_staged.py); the price is one extra generator
forward pass.
"""
from __future__ import annotations

import contextlib
from typing import Callable, Iterator, Tuple

import torch

from .generators import Cond, Generator, slice_cond

AutocastFactory = Callable[[], contextlib.AbstractContextManager]


def make_autocast(device: torch.device, mode: str) -> AutocastFactory:
    """mode: none | bf16 | fp16. Mixed precision is only enabled on CUDA."""
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if mode == "none" or device.type != "cuda":
        return contextlib.nullcontext
    if mode not in dtypes:
        raise ValueError(f"train.autocast must be none, bf16 or fp16, got {mode!r}")
    return lambda: torch.autocast(device_type="cuda", dtype=dtypes[mode])


def chunks(total: int, size: int) -> Iterator[slice]:
    for start in range(0, total, size):
        yield slice(start, min(start + size, total))


@torch.no_grad()
def forward_no_grad(
    generator: Generator,
    encoder: torch.nn.Module,
    noise: torch.Tensor,
    cond: Cond,
    gen_chunk: int,
    decode_chunk: int,
    encode_chunk: int,
    autocast: AutocastFactory,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (latents, outputs, features), all detached."""
    n = noise.shape[0]
    with autocast():
        latents = torch.cat([generator.generate(noise[s], slice_cond(cond, s)).float() for s in chunks(n, gen_chunk)])
        outputs = torch.cat([generator.decode(latents[s]).float() for s in chunks(n, decode_chunk)])
        feats = torch.cat([encoder(outputs[s]).float() for s in chunks(n, encode_chunk)])
    return latents, outputs, feats


def vjp(
    fn: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    cotangent: torch.Tensor,
    chunk_size: int,
    autocast: AutocastFactory,
) -> torch.Tensor:
    """d <fn(inputs), cotangent> / d inputs, computed chunk by chunk."""
    grads = []
    for s in chunks(inputs.shape[0], chunk_size):
        x = inputs[s].detach().requires_grad_(True)
        with autocast():
            y = fn(x)
        (grad,) = torch.autograd.grad(y, x, grad_outputs=cotangent[s].to(y.dtype))
        grads.append(grad.float())
    return torch.cat(grads)


def backward_through_generator(
    generator: Generator,
    noise: torch.Tensor,
    cond: Cond,
    latent_grad: torch.Tensor,
    chunk_size: int,
    autocast: AutocastFactory,
) -> None:
    """Accumulates d L / d theta into the generator's ``.grad`` fields."""
    for s in chunks(noise.shape[0], chunk_size):
        with autocast():
            latents = generator.generate(noise[s], slice_cond(cond, s))
        (latents.float() * latent_grad[s]).sum().backward()
