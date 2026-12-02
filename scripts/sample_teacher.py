"""Step 0a: sample reference images from the frozen multi-step teacher.

    python scripts/sample_teacher.py --config configs/flux2_klein.yaml --num 5000 \
        --out-dir outputs/flux2_klein/reference/images

Uses generator.flux2_klein.teacher_steps / teacher_guidance_scale and the prompts in
data.prompts_file (cycled). Images are written as PNG; prompts.txt lists the prompt of each.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--num", type=int, required=True)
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
    prompts = PromptSource(cfg.data.prompts_file, cfg.train.seed)
    autocast = make_autocast(device, cfg.train.autocast)
    rng = torch.Generator().manual_seed(cfg.train.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    used_prompts = []
    for s in chunks(args.num, args.batch_size or cfg.train.batch_size):
        batch_prompts = prompts.fixed(s.stop - s.start, offset=s.start)
        with autocast():
            images = generator.teacher_sample(generator=rng, prompt=batch_prompts)
        for offset, image in enumerate(images):
            save_image(image, out_dir / f"{s.start + offset:06d}.png")
        used_prompts.extend(batch_prompts)
        print(f"{s.stop}/{args.num}", flush=True)
    (out_dir / "prompts.txt").write_text("\n".join(used_prompts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
