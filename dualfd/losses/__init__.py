from ..projection import Projector
from .base import DistributionLoss
from .closed_form_fd import ClosedFormFDLoss
from .dual_fd import DualFDLoss
from .higher_order import HermiteMomentMatcher


def build_loss(cfg, projector: Projector, reference_features=None) -> DistributionLoss:
    """cfg: LossConfig. ``reference_features`` (raw encoder features) is needed for higher_order."""
    loss = _build_frechet_part(cfg, projector)
    if cfg.higher_order.enabled:
        if reference_features is None:
            raise ValueError("loss.higher_order.enabled needs data.reference_features")
        ho = cfg.higher_order
        matcher = HermiteMomentMatcher(
            projector.dim, list(ho.orders), ho.num_random_directions, ho.clip, ho.ema_decay, ho.seed
        )
        matcher.set_reference(projector(reference_features))
        loss.add_higher_order(matcher, ho.weight, ho.start_after_updates)
    return loss


def _build_frechet_part(cfg, projector: Projector) -> DistributionLoss:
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


__all__ = ["ClosedFormFDLoss", "DistributionLoss", "DualFDLoss", "HermiteMomentMatcher", "build_loss"]
