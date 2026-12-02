"""Step 0c: mean and covariance of a feature file.

    python scripts/compute_stats.py --features outputs/flux2_klein/reference/feats_dinov2.pt \
        --out outputs/flux2_klein/reference/stats_dinov2.pt
"""
import argparse

from dualfd.io import load_features
from dualfd.stats import moments, save_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    data = load_features(args.features)
    feats = data["features"]
    mean, cov = moments(feats)
    save_stats(args.out, mean, cov, n=feats.shape[0], encoder=data["encoder"])
    n, dim = feats.shape
    print(f"saved statistics of {n} features (dim {dim}, encoder {data['encoder']}) to {args.out}")
    if n < 2 * dim:
        print(f"warning: only {n} samples for {dim} dimensions; keep projection.k well below {n}")


if __name__ == "__main__":
    main()
