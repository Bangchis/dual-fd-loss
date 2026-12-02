from ..projection import Projector
from .base import DistributionLoss
from .closed_form_fd import ClosedFormFDLoss
from .dual_fd import DualFDLoss


def build_loss(cfg, projector: Projector) -> DistributionLoss:
    """cfg: LossConfig."""
    common = dict(normalize=cfg.normalize, normalize_eps=cfg.normalize_eps)
    if cfg.type == "dual_fd":
        return DualFDLoss(
            projector,
            critic_lr=cfg.dual.critic_lr,
            lr_decay_steps=cfg.dual.lr_decay_steps,
            max_rel_step=cfg.dual.max_rel_step,
            eig_clip=cfg.dual.eig_clip,
            **common,
        )
    if cfg.type == "closed_form_fd":
        return ClosedFormFDLoss(
            projector,
            ema_decay=cfg.closed_form.ema_decay,
            shrinkage=cfg.closed_form.shrinkage,
            solve_every=cfg.closed_form.solve_every,
            eps=cfg.closed_form.eps,
            **common,
        )
    raise ValueError(f"unknown loss type {cfg.type!r}; use 'dual_fd' or 'closed_form_fd'")


__all__ = ["ClosedFormFDLoss", "DistributionLoss", "DualFDLoss", "build_loss"]
