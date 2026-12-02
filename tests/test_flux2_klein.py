"""Mechanics of the FLUX.2 klein adapter, on tiny randomly initialised components.

These tests do not download or validate the real model; they check shapes, the sigma
schedule, gradient flow to the LoRA weights and teacher sampling with adapters disabled.
"""
import contextlib

import pytest
import torch
from omegaconf import OmegaConf

diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
if not hasattr(diffusers, "Flux2KleinPipeline"):
    pytest.skip("this diffusers version has no Flux2KleinPipeline", allow_module_level=True)

from dualfd.config import Flux2KleinConfig  # noqa: E402
from dualfd.generators.flux2_klein import Flux2KleinGenerator  # noqa: E402
from dualfd.staged import backward_through_generator, forward_no_grad, vjp  # noqa: E402

TEXT_DIM, SIZE = 24, 32


def tiny_pipe():
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel

    transformer = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=TEXT_DIM, timestep_guidance_channels=32,
        axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False,
    )
    vae = AutoencoderKLFlux2(
        block_out_channels=(8, 16), down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4,
        norm_num_groups=4, sample_size=SIZE,
    )
    return Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(), vae=vae, text_encoder=None, tokenizer=None, transformer=transformer
    )


def make_generator(**overrides) -> Flux2KleinGenerator:
    cfg = OmegaConf.structured(Flux2KleinConfig)
    cfg = OmegaConf.merge(
        cfg,
        dict(model_id="tiny-random", height=SIZE, width=SIZE, weights_dtype="fp32", lora_rank=4, lora_alpha=4,
             lora_target_modules=["to_q", "to_k", "to_v", "to_out.0", "to_qkv_mlp_proj"],
             gradient_checkpointing=False, teacher_steps=2),
        overrides,
    )
    return Flux2KleinGenerator(cfg, "cpu", pipe=tiny_pipe())


def make_cond(generator, batch):
    embeds = torch.randn(batch, 5, TEXT_DIM)
    return {"prompt_embeds": embeds, "text_ids": generator.pipe._prepare_text_ids(embeds)}


def test_only_lora_weights_are_trainable():
    generator = make_generator()
    names = [n for n, p in generator.transformer.named_parameters() if p.requires_grad]
    assert names and all("lora" in n for n in names)
    assert not any(p.requires_grad for p in generator.vae.parameters())
    assert set(generator.trainable_state_dict()) == set(names)


def test_shapes_and_value_range():
    generator = make_generator()
    noise = generator.sample_noise(3, "cpu")
    cond = make_cond(generator, 3)
    latents = generator.generate(noise, cond)
    images = generator.decode(latents)
    assert latents.shape == (3, noise.shape[2] * noise.shape[3], noise.shape[1])
    assert images.shape == (3, 3, SIZE, SIZE)
    assert images.min() >= 0 and images.max() <= 1


def test_one_step_is_a_single_euler_step_from_sigma_one():
    """With num_steps = 1 the student output is  noise - velocity(noise, sigma = 1)."""
    generator = make_generator(num_steps=1)
    noise = generator.sample_noise(2, "cpu")
    cond = make_cond(generator, 2)
    with torch.no_grad():
        latents = generator.generate(noise, cond)
        packed = generator.pipe._pack_latents(noise)
        velocity = generator.transformer(
            hidden_states=packed, timestep=torch.ones(2), guidance=None,
            encoder_hidden_states=cond["prompt_embeds"], txt_ids=cond["text_ids"],
            img_ids=generator.pipe._prepare_latent_ids(noise), return_dict=False,
        )[0]
    assert torch.allclose(latents, packed - velocity, atol=1e-5)


def test_student_matches_the_pipeline_when_given_the_same_steps():
    """LoRA starts at zero, so an n-step student must reproduce the pipeline run for n steps
    without guidance."""
    steps = 3
    generator = make_generator(num_steps=steps)
    noise = generator.sample_noise(2, "cpu")
    cond = make_cond(generator, 2)
    with torch.no_grad():
        student = generator.decode(generator.generate(noise, cond))
        reference = generator.pipe(
            prompt_embeds=cond["prompt_embeds"], latents=noise, height=SIZE, width=SIZE,
            num_inference_steps=steps, guidance_scale=1.0, output_type="pt",
        ).images
    assert torch.allclose(student, reference.float(), atol=1e-4)


@pytest.mark.parametrize("num_steps", [1, 2])
def test_staged_backward_reaches_the_lora_weights(num_steps):
    generator = make_generator(num_steps=num_steps)
    # LoRA "B" matrices start at zero, which blocks the gradient to "A"; perturb them.
    for name, p in generator.transformer.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.02)
    encoder = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * SIZE * SIZE, 8)).requires_grad_(False)
    noise = generator.sample_noise(3, "cpu")
    cond = make_cond(generator, 3)
    autocast = contextlib.nullcontext

    # end-to-end reference
    generator.zero_grad()
    encoder(generator.decode(generator.generate(noise, cond))).pow(2).mean().backward()
    expected = [p.grad.clone() for p in generator.trainable_parameters()]
    assert any(g.abs().max() > 0 for g in expected)

    generator.zero_grad()
    latents, outputs, feats = forward_no_grad(generator, encoder, noise, cond, 2, 1, 2, autocast)
    feats_in = feats.clone().requires_grad_(True)
    (feat_grad,) = torch.autograd.grad(feats_in.pow(2).mean(), feats_in)
    output_grad = vjp(encoder, outputs, feat_grad, 2, autocast)
    latent_grad = vjp(generator.decode, latents, output_grad, 1, autocast)
    backward_through_generator(generator, noise, cond, latent_grad, 2, autocast)
    for got, want in zip((p.grad for p in generator.trainable_parameters()), expected):
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-3)


def test_teacher_sampling_ignores_the_lora_weights():
    generator = make_generator()
    embeds = torch.randn(2, 5, TEXT_DIM)

    def sample():
        return generator.teacher_sample(
            generator=torch.Generator().manual_seed(0), prompt_embeds=embeds, negative_prompt_embeds=embeds
        )

    before = sample()
    for name, p in generator.transformer.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.5)
    after = sample()
    assert before.shape == (2, 3, SIZE, SIZE)
    assert torch.allclose(before, after, atol=1e-6)
    # ... while the student does change, and adapters are active again afterwards
    noise, cond = generator.sample_noise(2, "cpu"), make_cond(generator, 2)
    with torch.no_grad():
        with_lora = generator.generate(noise, cond)
        generator.transformer.disable_adapters()
        without_lora = generator.generate(noise, cond)
        generator.transformer.enable_adapters()
    assert not torch.allclose(with_lora, without_lora)


def test_trainable_state_dict_round_trip():
    a, b = make_generator(), make_generator()
    for name, p in a.transformer.named_parameters():
        if "lora" in name:
            torch.nn.init.normal_(p, std=0.1)
    b.load_trainable_state_dict(a.trainable_state_dict())
    for (name_a, pa), (name_b, pb) in zip(a.transformer.named_parameters(), b.transformer.named_parameters()):
        if "lora" in name_a:
            assert torch.equal(pa, pb)
