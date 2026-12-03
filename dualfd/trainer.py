"""Training loop: a generator post-trained with a feature-distribution loss."""
from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Dict, Optional

import torch
from omegaconf import OmegaConf

from .config import save_config
from .data import PromptSource
from .encoders import build_encoder
from .generators import Cond, build_generator
from .io import load_features
from .losses import build_loss
from .metrics import hermite_moment_errors, sliced_wasserstein
from .monitor import (
    JsonlLogger,
    color_stats,
    diversity_stats,
    is_image_batch,
    save_image_grid,
    within_group_stats,
)
from .projection import Projector
from .staged import backward_through_generator, chunks, forward_no_grad, make_autocast, vjp
from .stats import RunningMoments, frechet_distance, load_stats
from .utils import resolve_device, seed_everything


class Trainer:
    def __init__(self, cfg, echo: bool = True):
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        seed_everything(cfg.train.seed)
        self.out = Path(cfg.train.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        save_config(cfg, str(self.out / "config.yaml"))
        self.autocast = make_autocast(self.device, cfg.train.autocast)

        # Models.
        self.generator = build_generator(cfg.generator, self.device)
        self.encoder = build_encoder(cfg.encoder).to(self.device)
        self.reference = self._load_reference(cfg.data.reference_stats, self.encoder.name)
        projector = Projector(
            self.reference["mu"], self.reference["sigma"], cfg.projection.mode, cfg.projection.k, cfg.projection.eps
        )
        # Reference features (optional): needed for higher-order matching and sample-based metrics.
        self.reference_points: Optional[torch.Tensor] = None
        reference_features = None
        if cfg.data.reference_features is not None:
            data = load_features(cfg.data.reference_features)
            if data["encoder"] != self.encoder.name:
                warnings.warn(f"reference features use encoder {data['encoder']!r}, not {self.encoder.name!r}")
            reference_features = data["features"]
            self.reference_points = projector(reference_features)  # in the working space, on CPU
        self.loss = build_loss(cfg.loss, projector, reference_features).to(self.device)

        self.heldout_encoder = None
        if cfg.eval.heldout_encoder is not None:
            if cfg.eval.heldout_reference_stats is None:
                raise ValueError("eval.heldout_encoder needs eval.heldout_reference_stats")
            self.heldout_encoder = build_encoder(cfg.eval.heldout_encoder).to(self.device)
            self.heldout_reference = self._load_reference(
                cfg.eval.heldout_reference_stats, self.heldout_encoder.name
            )

        # Optimisation.
        self.params = self.generator.trainable_parameters()
        self.optimizer = torch.optim.AdamW(
            self.params, lr=cfg.train.lr, betas=tuple(cfg.train.betas), weight_decay=cfg.train.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_factor)
        self.step = 0

        # Data and the fixed evaluation set.
        self.prompts = PromptSource(cfg.data.prompts_file, cfg.train.seed)
        fixed_rng = torch.Generator().manual_seed(cfg.train.seed + 1)
        self.fixed_noise = self.generator.sample_noise(cfg.eval.num_fixed, self.device, fixed_rng)
        repeats = cfg.eval.fixed_prompt_repeats
        if repeats < 1 or cfg.eval.num_fixed % repeats:
            raise ValueError("eval.num_fixed must be a positive multiple of eval.fixed_prompt_repeats")
        distinct = self.prompts.fixed(cfg.eval.num_fixed // repeats)
        fixed_prompts = None if distinct is None else [p for p in distinct for _ in range(repeats)]
        self.fixed_cond = self.generator.encode_prompts(fixed_prompts)
        self.measure_within_prompt = repeats > 1 and fixed_prompts is not None

        self.train_log = JsonlLogger(self.out, "train", echo)
        self.eval_log = JsonlLogger(self.out, "eval", echo)
        if cfg.train.resume is not None:
            self.load(cfg.train.resume)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _load_reference(path: str, encoder_name: str) -> dict:
        stats = load_stats(path)
        if stats.get("encoder") not in (None, encoder_name):
            warnings.warn(f"{path} was computed with encoder {stats['encoder']!r}, but {encoder_name!r} is in use")
        return stats

    def _lr_factor(self, step: int) -> float:
        cfg = self.cfg.train
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.lr_schedule == "constant":
            return 1.0
        if cfg.lr_schedule == "cosine":
            progress = (step - cfg.warmup_steps) / max(cfg.steps - cfg.warmup_steps, 1)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        raise ValueError(f"train.lr_schedule must be constant or cosine, got {cfg.lr_schedule!r}")

    def _forward(self, noise: torch.Tensor, cond: Cond):
        gen = self.cfg.generator
        return forward_no_grad(
            self.generator, self.encoder, noise, cond,
            gen.chunk_size, gen.decode_chunk_size, self.cfg.encoder.chunk_size, self.autocast,
        )

    def _sample_features(self, num: int) -> torch.Tensor:
        """Features of ``num`` freshly generated samples (random prompts and noise, no gradient)."""
        feats = []
        for s in chunks(num, self.cfg.train.batch_size):
            n = s.stop - s.start
            cond = self.generator.encode_prompts(self.prompts.sample(n))
            feats.append(self._forward(self.generator.sample_noise(n, self.device), cond)[2])
        return torch.cat(feats)

    # ------------------------------------------------------------ training
    def train_step(self) -> Dict[str, float]:
        cfg = self.cfg
        batch = cfg.train.batch_size
        cond = self.generator.encode_prompts(self.prompts.sample(batch))
        noise = self.generator.sample_noise(batch, self.device)

        # 1. everything without gradient
        latents, outputs, feats = self._forward(noise, cond)
        stat_feats = feats
        if cfg.train.stat_refresh_batch > 0:
            stat_feats = torch.cat([feats, self._sample_features(cfg.train.stat_refresh_batch)])

        # 2. loss and its gradient w.r.t. the features
        if not cfg.loss.lagged:
            self.loss.update(stat_feats)
        feats_in = feats.clone().requires_grad_(True)
        loss = self.loss(feats_in)
        (feat_grad,) = torch.autograd.grad(loss, feats_in)
        if cfg.loss.lagged:
            self.loss.update(stat_feats)

        # 3-4. chain rule through the frozen encoder and decoder
        output_grad = vjp(self.encoder, outputs, feat_grad, cfg.encoder.chunk_size, self.autocast)
        latent_grad = vjp(self.generator.decode, latents, output_grad, cfg.generator.decode_chunk_size, self.autocast)

        # 5. generator with gradient
        self.optimizer.zero_grad(set_to_none=True)
        backward_through_generator(self.generator, noise, cond, latent_grad, cfg.generator.chunk_size, self.autocast)
        max_norm = cfg.train.grad_clip if cfg.train.grad_clip is not None else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, max_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        return {
            "loss": loss.item(),
            "feat_grad_norm": feat_grad.norm().item(),
            "grad_norm": float(grad_norm),
            "lr": self.scheduler.get_last_lr()[0],
        }

    def warm_start(self) -> None:
        """Initialise the statistics / critic before the first generator update."""
        cfg = self.cfg.train
        if cfg.warm_start_features is not None:
            data = load_features(cfg.warm_start_features)
            if data["encoder"] != self.encoder.name:
                raise ValueError(f"{cfg.warm_start_features} uses encoder {data['encoder']!r}, not {self.encoder.name!r}")
            feats = data["features"].to(self.device)
            rng = torch.Generator().manual_seed(cfg.seed)
            for _ in range(cfg.warm_start_epochs):
                order = torch.randperm(feats.shape[0], generator=rng).to(self.device)
                self.loss.warm_start(feats[order], cfg.batch_size)
        elif cfg.warm_start_samples > 0:
            self.loss.warm_start(self._sample_features(cfg.warm_start_samples), cfg.batch_size)

    # ---------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        _, outputs, feats = self._forward(self.fixed_noise, self.fixed_cond)
        metrics.update(diversity_stats(feats))
        if self.measure_within_prompt:
            metrics.update(within_group_stats(feats, self.cfg.eval.fixed_prompt_repeats))
        if is_image_batch(outputs):
            metrics.update(color_stats(outputs))
            save_image_grid(outputs, self.out / "samples" / f"step_{self.step:07d}.png")
        metrics.update(self.loss.metrics())
        if self.cfg.eval.fd_samples > 0:
            metrics.update(self._fd_metrics())
        return metrics

    def _fd_metrics(self) -> Dict[str, float]:
        cfg = self.cfg
        rng = torch.Generator().manual_seed(cfg.train.seed + 2)
        train_moments: Optional[RunningMoments] = None
        heldout_moments: Optional[RunningMoments] = None
        points = []  # generated features in the working space, for the sample-based metrics
        for s in chunks(cfg.eval.fd_samples, cfg.train.batch_size):
            n = s.stop - s.start
            cond = self.generator.encode_prompts(self.prompts.fixed(n, offset=cfg.eval.num_fixed + s.start))
            _, outputs, feats = self._forward(self.generator.sample_noise(n, self.device, rng), cond)
            train_moments = train_moments or RunningMoments(feats.shape[1])
            train_moments.update(feats)
            if self.reference_points is not None:
                points.append(self.loss.projector(feats).cpu())
            if self.heldout_encoder is not None:
                with self.autocast():
                    held = torch.cat(
                        [self.heldout_encoder(outputs[c]).float() for c in chunks(n, cfg.eval.heldout_encoder.chunk_size)]
                    )
                heldout_moments = heldout_moments or RunningMoments(held.shape[1])
                heldout_moments.update(held)

        mean, cov = train_moments.mean(), train_moments.cov()
        projector = self.loss.projector
        work_mean, work_cov = projector.project_moments(mean, cov)
        metrics = {
            "fd/train_encoder": frechet_distance(mean, cov, self.reference["mu"], self.reference["sigma"]),
            "fd/working_space": frechet_distance(
                work_mean, work_cov, torch.zeros_like(work_mean), projector.sigma_real.cpu()
            ),
        }
        if heldout_moments is not None:
            metrics["fd/heldout_encoder"] = frechet_distance(
                heldout_moments.mean(), heldout_moments.cov(),
                self.heldout_reference["mu"], self.heldout_reference["sigma"],
            )
        if self.reference_points is not None:
            metrics.update(self._sample_metrics(torch.cat(points)))
        return metrics

    def _sample_metrics(self, generated: torch.Tensor) -> Dict[str, float]:
        """Metrics that see beyond two moments, on directions not used for training."""
        cfg = self.cfg
        ho = cfg.loss.higher_order
        seed = ho.seed + 1  # never the training directions
        metrics = {
            "sample/sliced_wasserstein": sliced_wasserstein(
                generated, self.reference_points, cfg.eval.num_metric_directions, seed
            )
        }
        errors = hermite_moment_errors(
            generated, self.reference_points, list(ho.orders), cfg.eval.num_metric_directions, ho.clip, seed
        )
        metrics.update({f"sample/moment_err_order{n}": value for n, value in errors.items()})
        return metrics

    # --------------------------------------------------------- checkpoints
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": self.step,
                "generator": self.generator.trainable_state_dict(),
                "loss": self.loss.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "config": OmegaConf.to_container(self.cfg, resolve=True),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.generator.load_trainable_state_dict(state["generator"])
        self.loss.load_state_dict(state["loss"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = state["step"]

    # ----------------------------------------------------------------- run
    def fit(self) -> Dict[str, float]:
        cfg = self.cfg.train
        metrics: Dict[str, float] = {}
        if self.step == 0:
            self.warm_start()
            metrics = self.evaluate()
            self.eval_log.log(self.step, metrics)
        while self.step < cfg.steps:
            train_metrics = self.train_step()
            last = self.step == cfg.steps
            if self.step % cfg.log_every == 0 or last:
                self.train_log.log(self.step, train_metrics)
            if self.step % cfg.eval_every == 0 or last:
                metrics = self.evaluate()
                self.eval_log.log(self.step, metrics)
            if self.step % cfg.save_every == 0 or last:
                self.save(self.out / "checkpoints" / f"step_{self.step:07d}.pt")
        return metrics
