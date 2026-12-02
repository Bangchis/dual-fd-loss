"""Step 0d: check the critic on cached features, before any generator training.

    python scripts/check_critic.py --config configs/flux2_klein.yaml \
        --features outputs/flux2_klein/student_init/feats_dinov2.pt

Feeds the student features to the dual critic in minibatches of train.batch_size and reports
the Fréchet distance to the reference statistics (in the working space) of
    * the student features as they are,
    * the student features moved by the learned critic  x -> A x + b,
    * the student features moved by the exact closed-form map (the best an affine map can do).
The run is healthy if the critic stays finite and the second number is far below the first.
"""
import argparse
import json
from pathlib import Path

import torch

from dualfd.config import load_config
from dualfd.io import load_features
from dualfd.losses import build_loss
from dualfd.projection import Projector
from dualfd.stats import frechet_distance, gaussian_ot_map, load_stats, moments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--features", required=True, help="student features (scripts/extract_features.py)")
    parser.add_argument("--epochs", type=int, default=3, help="passes over the feature file")
    parser.add_argument("--out", default=None, help="optional JSON report")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, list(args.overrides) + ["loss.type=dual_fd"])
    torch.manual_seed(cfg.train.seed)
    reference = load_stats(cfg.data.reference_stats)
    data = load_features(args.features)
    if reference.get("encoder") not in (None, data["encoder"]):
        raise SystemExit(f"encoder mismatch: reference {reference['encoder']!r} vs features {data['encoder']!r}")
    feats = data["features"]

    projector = Projector(reference["mu"], reference["sigma"], cfg.projection.mode, cfg.projection.k, cfg.projection.eps)
    critic = build_loss(cfg.loss, projector)
    x = projector(feats).double()
    zero, real = torch.zeros(projector.dim, dtype=torch.float64), projector.sigma_real

    def fd(points: torch.Tensor) -> float:
        return frechet_distance(*moments(points), zero, real)

    updates = 0
    for _ in range(args.epochs):
        for index in torch.randperm(feats.shape[0]).split(cfg.train.batch_size):
            critic.update(feats[index])
            updates += 1

    mean, cov = moments(x)
    exact = gaussian_ot_map(cov, real, cfg.projection.eps)
    report = {
        "num_features": feats.shape[0],
        "working_dim": projector.dim,
        "batch_size": cfg.train.batch_size,
        "critic_updates": updates,
        "critic_finite": bool(torch.isfinite(critic.A).all() and torch.isfinite(critic.b).all()),
        "fd_student": fd(x),
        "fd_after_dual_critic": fd(x @ critic.A + critic.b),
        "fd_after_closed_form_map": fd((x - mean) @ exact),
        "relative_map_error": ((critic.A - exact).norm() / exact.norm()).item(),
        **critic.metrics(),
    }
    for key, value in report.items():
        print(f"{key:>28s}: {value:.6g}" if isinstance(value, float) else f"{key:>28s}: {value}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
