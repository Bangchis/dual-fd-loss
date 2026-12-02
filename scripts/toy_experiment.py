"""Synthetic sanity experiment (CPU, about a minute).

    python scripts/toy_experiment.py --config configs/toy.yaml
    python scripts/toy_experiment.py --config configs/toy.yaml --batch-sizes 4 16 64 --losses dual_fd closed_form_fd

Trains the toy MLP generator towards a mixture of Gaussians with each loss and batch size,
keeping the total number of generated samples fixed (steps * batch_size as in the config).
"""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

from dualfd.config import load_config
from dualfd.generators.toy import toy_target_samples
from dualfd.stats import moments, save_stats
from dualfd.trainer import Trainer

REFERENCE_SAMPLES = 50_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None, help="default: train.batch_size")
    parser.add_argument("--losses", nargs="+", default=["dual_fd", "closed_form_fd"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="default: train.seed")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    base = load_config(args.config, args.overrides)
    target = toy_target_samples(REFERENCE_SAMPLES, base.generator.toy.data_dim, base.train.seed)
    mean, cov = moments(target)
    save_stats(base.data.reference_stats, mean, cov, n=REFERENCE_SAMPLES, encoder="identity")

    total_samples = base.train.steps * base.train.batch_size
    root = Path(base.train.output_dir).parent
    seeds = args.seeds or [base.train.seed]
    rows = []
    for loss in args.losses:
        for batch in args.batch_sizes or [base.train.batch_size]:
            steps = total_samples // batch
            fd_start, fd_end, diversity = [], [], []
            for seed in seeds:
                cfg = OmegaConf.merge(
                    base,
                    OmegaConf.from_dotlist(
                        [
                            f"loss.type={loss}",
                            f"train.seed={seed}",
                            f"train.batch_size={batch}",
                            f"train.steps={steps}",
                            f"train.eval_every={steps}",
                            f"train.save_every={steps}",
                            f"train.log_every={steps}",
                            f"train.output_dir={root / f'{loss}_b{batch}_s{seed}'}",
                        ]
                    ),
                )
                trainer = Trainer(cfg, echo=False)
                fd_start.append(trainer.evaluate()["fd/train_encoder"])
                end = trainer.fit()
                fd_end.append(end["fd/train_encoder"])
                diversity.append(end["diversity/mean_pairwise_dist"])
            rows.append((loss, batch, steps, fd_start, fd_end, diversity))
            print(f"done: {loss} batch {batch}", flush=True)

    def summary(values):
        mean = sum(values) / len(values)
        return f"{mean:.2f} [{min(values):.2f}, {max(values):.2f}]"

    print(f"\n{len(seeds)} seed(s); cells are mean [min, max]")
    print(f"{'loss':<16}{'batch':>6}{'steps':>8}{'FD start':>26}{'FD end':>26}{'diversity':>24}")
    for loss, batch, steps, fd_start, fd_end, diversity in rows:
        print(f"{loss:<16}{batch:>6}{steps:>8}{summary(fd_start):>26}{summary(fd_end):>26}{summary(diversity):>24}")


if __name__ == "__main__":
    main()
