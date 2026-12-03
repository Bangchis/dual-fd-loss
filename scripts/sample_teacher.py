"""Step 0a: sample reference images from the frozen multi-step teacher.

    python scripts/sample_teacher.py --config configs/flux2_klein.yaml --num 5000 \
        --out-dir outputs/flux2_klein/reference/images

Several GPUs: give each process its own slice of the image indices with --start, e.g. 4 x 1250:

    CUDA_VISIBLE_DEVICES=0 python scripts/sample_teacher.py ... --start 0    --num 1250 &
    CUDA_VISIBLE_DEVICES=1 python scripts/sample_teacher.py ... --start 1250 --num 1250 &

Uses generator.flux2_klein.teacher_steps / teacher_guidance_scale and the prompts in
data.prompts_file (image i gets prompt i, cycled). Images are written as <index>.png; the prompt
of each image is listed in prompts_<start>.txt. Images that already exist are skipped, so an
interrupted run can simply be started again. The noise of a batch depends only on train.seed and
the index of its first image, so the result does not depend on how the indices are split.
"""
import argparse
from pathlib import Path

import torch

from dualfd.config import load_config
from dualfd.data import PromptSource
from dualfd.generators import build_generator
from dualfd.io import save_image
from dualfd.staged import chunks, make_autocast
from dualfd.utils import resolve_device, seed_everything

_SEED_STRIDE = 1_000_003  # keeps (seed, batch index) pairs from colliding


def sample_shard(generator, prompts: PromptSource, start: int, num: int, batch_size: int, seed: int,
                 out_dir: Path, autocast) -> int:
    """Write images start .. start+num-1. Returns how many were generated (not skipped)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = 0
    used_prompts = []
    for s in chunks(num, batch_size):
        first, count = start + s.start, s.stop - s.start
        batch_prompts = prompts.fixed(count, offset=first)
        used_prompts.extend(batch_prompts)
        paths = [out_dir / f"{first + i:06d}.png" for i in range(count)]
        if all(path.exists() for path in paths):
            continue
        rng = torch.Generator().manual_seed(seed * _SEED_STRIDE + first)
        with autocast():
            images = generator.teacher_sample(generator=rng, prompt=batch_prompts)
        for path, image in zip(paths, images):
            save_image(image, path)
        generated += count
        print(f"{start + s.stop}/{start + num}", flush=True)
    (out_dir / f"prompts_{start:06d}.txt").write_text("\n".join(used_prompts) + "\n", encoding="utf-8")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--num", type=int, required=True, help="number of images written by this process")
    parser.add_argument("--start", type=int, default=0, help="index of the first image (for sharding)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=None, help="default: train.batch_size")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = resolve_device(cfg.train.device)
    seed_everything(cfg.train.seed)
    generator = build_generator(cfg.generator, device)
    if not hasattr(generator, "teacher_sample"):
        raise SystemExit(f"generator type {cfg.generator.type!r} has no teacher to sample from")
    sample_shard(
        generator,
        PromptSource(cfg.data.prompts_file, cfg.train.seed),
        args.start,
        args.num,
        args.batch_size or cfg.train.batch_size,
        cfg.train.seed,
        Path(args.out_dir),
        make_autocast(device, cfg.train.autocast),
    )


if __name__ == "__main__":
    main()
