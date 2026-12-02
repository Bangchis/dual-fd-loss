"""FLUX.2 [klein] as a few-step student with LoRA, on top of diffusers.

The student starts from the pretrained multi-step model and is run with
``num_steps`` Euler steps (1 by default) on the same sigma schedule the
diffusers pipeline would use for that number of steps.

Status: the mechanics (shapes, gradient flow to the LoRA weights, teacher
sampling with adapters disabled) are covered by tests/test_flux2_klein.py with
tiny randomly initialised components.  It has NOT been run with the real
pretrained weights.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from .base import Cond, Generator

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class Flux2KleinGenerator(Generator):
    def __init__(self, cfg, device, pipe=None):
        """cfg: Flux2KleinConfig. ``pipe`` may be injected (tests); otherwise it is loaded."""
        super().__init__()
        from diffusers import Flux2KleinPipeline
        from diffusers.training_utils import cast_training_params
        from peft import LoraConfig

        if pipe is None:
            pipe = Flux2KleinPipeline.from_pretrained(cfg.model_id, torch_dtype=_DTYPES[cfg.weights_dtype])
        pipe.set_progress_bar_config(disable=True)
        self.cfg = cfg
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.vae = pipe.vae

        self.transformer.requires_grad_(False)
        self.vae.requires_grad_(False).eval()
        if pipe.text_encoder is not None:
            pipe.text_encoder.requires_grad_(False).eval()

        if not cfg.lora_target_modules:
            raise ValueError("generator.flux2_klein.lora_target_modules must list the layers to adapt")
        self.transformer.add_adapter(
            LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, target_modules=list(cfg.lora_target_modules))
        )
        cast_training_params(self.transformer, dtype=torch.float32)
        if cfg.gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()

        self.to(device)
        self.text_device = torch.device(device if cfg.text_encoder_device == "same" else cfg.text_encoder_device)
        if pipe.text_encoder is not None:
            pipe.text_encoder.to(self.text_device)

        scale = pipe.vae_scale_factor * 2
        self.latent_height = 2 * (cfg.height // scale)
        self.latent_width = 2 * (cfg.width // scale)
        self.latent_channels = self.transformer.config.in_channels // 4
        self._sigmas: Optional[torch.Tensor] = None

    # ------------------------------------------------------------ sampling
    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def sample_noise(self, batch_size: int, device, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        shape = (batch_size, self.latent_channels * 4, self.latent_height // 2, self.latent_width // 2)
        return torch.randn(shape, generator=generator).to(device)

    @torch.no_grad()
    def encode_prompts(self, prompts: Optional[List[str]]) -> Cond:
        if prompts is None:
            raise ValueError("FLUX.2 klein needs text prompts; set data.prompts_file")
        embeds, text_ids = self.pipe.encode_prompt(
            prompt=prompts, device=self.text_device, max_sequence_length=self.cfg.max_sequence_length
        )
        return {"prompt_embeds": embeds.to(self.device), "text_ids": text_ids.to(self.device)}

    def _student_sigmas(self, seq_len: int) -> torch.Tensor:
        """Sigma schedule of the pipeline for ``num_steps`` steps (ends at 0)."""
        if self._sigmas is None:
            from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

            steps = self.cfg.num_steps
            sigmas = np.linspace(1.0, 1 / steps, steps)
            mu = compute_empirical_mu(image_seq_len=seq_len, num_steps=steps)
            retrieve_timesteps(self.pipe.scheduler, steps, "cpu", sigmas=sigmas, mu=mu)
            self._sigmas = self.pipe.scheduler.sigmas.detach().clone().float()
        return self._sigmas

    def generate(self, noise: torch.Tensor, cond: Cond) -> torch.Tensor:
        """noise (B, C, h, w) -> clean latent tokens (B, h*w, C), float32."""
        batch = noise.shape[0]
        latent_ids = self.pipe._prepare_latent_ids(noise).to(noise.device)
        latents = self.pipe._pack_latents(noise).float()
        sigmas = self._student_sigmas(latents.shape[1]).to(noise.device)
        steps = self.cfg.num_steps
        for i in range(steps):
            needs_grad = torch.is_grad_enabled() and (self.cfg.grad_through_all_steps or i == steps - 1)
            with torch.set_grad_enabled(needs_grad):
                velocity = self.transformer(
                    hidden_states=latents.to(self.transformer.dtype),
                    timestep=sigmas[i].expand(batch).to(self.transformer.dtype),
                    guidance=None,
                    encoder_hidden_states=cond["prompt_embeds"],
                    txt_ids=cond["text_ids"],
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
                latents = latents + (sigmas[i + 1] - sigmas[i]) * velocity.float()
        return latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latent tokens (B, h*w, C) -> images (B, 3, H, W) in [0, 1]."""
        batch, _, channels = latents.shape
        grid = latents.transpose(1, 2).reshape(batch, channels, self.latent_height // 2, self.latent_width // 2)
        bn = self.vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1).to(grid.dtype)
        std = torch.sqrt(bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(grid.dtype)
        grid = self.pipe._unpatchify_latents(grid * std + mean)
        images = self.vae.decode(grid.to(self.vae.dtype), return_dict=False)[0]
        return (images.float() / 2 + 0.5).clamp(0, 1)

    # ------------------------------------------------------------- teacher
    @torch.no_grad()
    def teacher_sample(self, generator: Optional[torch.Generator] = None, **pipe_kwargs) -> torch.Tensor:
        """Images in [0, 1] from the frozen multi-step model (LoRA disabled).

        Pass ``prompt=[...]`` (needs the text encoder on the generator's device) or
        ``prompt_embeds=`` / ``negative_prompt_embeds=``.
        """
        self.transformer.disable_adapters()
        try:
            out = self.pipe(
                height=self.cfg.height,
                width=self.cfg.width,
                num_inference_steps=self.cfg.teacher_steps,
                guidance_scale=self.cfg.teacher_guidance_scale,
                max_sequence_length=self.cfg.max_sequence_length,
                generator=generator,
                output_type="pt",
                **pipe_kwargs,
            )
        finally:
            self.transformer.enable_adapters()
            self._sigmas = None  # the pipeline reset the shared scheduler
        return out.images.float()

    # ---------------------------------------------------------- parameters
    def trainable_parameters(self):
        return [p for p in self.transformer.parameters() if p.requires_grad]

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {n: p.detach().cpu() for n, p in self.transformer.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        _, unexpected = self.transformer.load_state_dict(state, strict=False)
        if unexpected:
            raise KeyError(f"unexpected keys in checkpoint: {unexpected[:5]}")
