"""Synthetic sanity experiments (CPU, minutes).

    # the two Fréchet losses at several batch sizes
    python scripts/toy_experiment.py --config configs/toy.yaml --batch-sizes 4 16 64 --seeds 0 1 2

    # does matching 3rd/4th moments help? data near a low-dimensional curved surface
    python scripts/toy_experiment.py --config configs/toy.yaml --target manifold \
        --higher-order off on --seeds 0 1 2 -- projection.k=8

Config overrides (key=value) go after a `--` separator.

Trains the toy MLP generator towards a synthetic target with every requested combination of
loss, higher-order term and batch size, keeping the total number of generated samples fixed
(steps * batch_size as in the config). Reported at the end of training, on fresh samples:

    FD        Fréchet distance in the raw data space (two moments only)
    FDw       Fréchet distance in the working space (after projection.mode / projection.k)
    SW        sliced 2-Wasserstein distance in the working space (whole distribution)
    err3/4    error of 3rd / 4th Hermite moments on random directions not used for training

The "floor" row is the same metrics for fresh samples of the target itself: what a perfect
generator would score with this many evaluation samples.
"""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

from dualfd.config import load_config
from dualfd.generators.toy import TOY_TARGETS, toy_target_samples
from dualfd.io import save_features
from dualfd.metrics import hermite_moment_errors, sliced_wasserstein
from dualfd.projection import Projector
from dualfd.stats import frechet_distance, moments, save_stats
from dualfd.trainer import Trainer

REFERENCE_SAMPLES = 50_000
COLUMNS = {
    "FD": "fd/train_encoder",
    "FDw": "fd/working_space",
    "SW": "sample/sliced_wasserstein",
    "err3": "sample/moment_err_order3",
    "err4": "sample/moment_err_order4",
}


def summary(values) -> str:
    mean = sum(values) / len(values)
    return f"{mean:.3f} [{min(values):.3f}, {max(values):.3f}]"


def metric_floor(cfg, mean, cov, target, fresh) -> dict:
    """The evaluation metrics for fresh target samples (a perfect generator)."""
    projector = Projector(mean, cov, cfg.projection.mode, cfg.projection.k, cfg.projection.eps)
    ho = cfg.loss.higher_order
    points, reference = projector(fresh), projector(target)
    work_mean, work_cov = moments(points)
    errors = hermite_moment_errors(points, reference, list(ho.orders), cfg.eval.num_metric_directions, ho.clip, ho.seed + 1)
    return {
        "FD": frechet_distance(*moments(fresh), mean, cov),
        "FDw": frechet_distance(work_mean, work_cov, work_mean * 0, projector.sigma_real),
        "SW": sliced_wasserstein(points, reference, cfg.eval.num_metric_directions, ho.seed + 1),
        "err3": errors[3],
        "err4": errors[4],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--target", choices=TOY_TARGETS, default="mixture")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None, help="default: train.batch_size")
    parser.add_argument("--losses", nargs="+", default=["dual_fd", "closed_form_fd"])
    parser.add_argument("--higher-order", nargs="+", choices=["off", "on"], default=["off"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="default: train.seed")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    base = load_config(args.config, args.overrides)
    if base.data.reference_features is None:
        raise SystemExit("set data.reference_features in the config (where to write the toy reference)")
    samples = toy_target_samples(
        REFERENCE_SAMPLES + base.eval.fd_samples, base.generator.toy.data_dim, base.train.seed, args.target
    )
    target, fresh = samples[:REFERENCE_SAMPLES], samples[REFERENCE_SAMPLES:]
    mean, cov = moments(target)
    save_stats(base.data.reference_stats, mean, cov, n=REFERENCE_SAMPLES, encoder="identity")
    save_features(base.data.reference_features, target, "identity", f"toy:{args.target}")
    floor = metric_floor(base, mean, cov, target, fresh)

    total_samples = base.train.steps * base.train.batch_size
    root = Path(base.train.output_dir).parent
    seeds = args.seeds or [base.train.seed]
    rows = []
    for loss in args.losses:
        for higher_order in args.higher_order:
            for batch in args.batch_sizes or [base.train.batch_size]:
                steps = total_samples // batch
                results = {name: [] for name in COLUMNS}
                for seed in seeds:
                    run_dir = root / f"{args.target}_{loss}_ho-{higher_order}_b{batch}_s{seed}"
                    cfg = OmegaConf.merge(
                        base,
                        OmegaConf.from_dotlist(
                            [
                                f"loss.type={loss}",
                                f"loss.higher_order.enabled={'true' if higher_order == 'on' else 'false'}",
                                f"train.seed={seed}",
                                f"train.batch_size={batch}",
                                f"train.steps={steps}",
                                f"train.eval_every={steps}",
                                f"train.save_every={steps}",
                                f"train.log_every={steps}",
                                f"train.output_dir={run_dir}",
                            ]
                        ),
                    )
                    end = Trainer(cfg, echo=False).fit()
                    for name, key in COLUMNS.items():
                        results[name].append(end[key])
                rows.append((loss, higher_order, batch, steps, results))
                print(f"done: {loss}, higher-order {higher_order}, batch {batch}", flush=True)

    print(f"\ntarget: {args.target}; {len(seeds)} seed(s); cells are mean [min, max] at the end of training")
    header = f"{'loss':<16}{'h.o.':>5}{'batch':>6}{'steps':>7}" + "".join(f"{name:>26}" for name in COLUMNS)
    print(header)
    for loss, higher_order, batch, steps, results in rows:
        cells = "".join(f"{summary(results[name]):>26}" for name in COLUMNS)
        print(f"{loss:<16}{higher_order:>5}{batch:>6}{steps:>7}{cells}")
    print(f"{'floor':<16}{'':>5}{'':>6}{'':>7}" + "".join(f"{floor[name]:>26.3f}" for name in COLUMNS))


if __name__ == "__main__":
    main()
