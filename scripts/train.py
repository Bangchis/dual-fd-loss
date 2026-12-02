"""Step 1: post-train a generator with a feature-distribution loss.

    python scripts/train.py --config configs/flux2_klein.yaml
    python scripts/train.py --config configs/flux2_klein.yaml loss.type=closed_form_fd \
        train.output_dir=outputs/flux2_klein/closed_form_fd
"""
import argparse

from dualfd.config import load_config
from dualfd.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key=value pairs overriding the config")
    args = parser.parse_args()
    Trainer(load_config(args.config, args.overrides)).fit()


if __name__ == "__main__":
    main()
