"""Step 0b: encode images into feature files.

Reference images in a folder (square, at the training resolution):
    python scripts/extract_features.py --config configs/flux2_klein.yaml --source folder \
        --images-dir outputs/flux2_klein/reference/images --out outputs/flux2_klein/reference/feats_dinov2.pt

Same folder with the held-out encoder (eval.heldout_encoder):
    ... --encoder heldout --out outputs/flux2_klein/reference/feats_clip.pt

Samples of the student at initialisation (LoRA is zero, so this is the base model run in
generator.flux2_klein.num_steps steps):
    python scripts/extract_features.py --config configs/flux2_klein.yaml --source student \
        --num 5000 --out outputs/flux2_klein/student_init/feats_dinov2.pt
"""
import argparse

import torch

from dualfd.config import load_config
from dualfd.data import PromptSource
from dualfd.encoders import build_encoder
from dualfd.generators import build_generator
from dualfd.io import list_images, load_image, save_features
from dualfd.staged import chunks, forward_no_grad, make_autocast
from dualfd.utils import resolve_device, seed_everything


@torch.no_grad()
def features_from_folder(folder, encoder, device, chunk_size, autocast) -> torch.Tensor:
    paths = list_images(folder)
    feats = []
    for s in chunks(len(paths), chunk_size):
        images = torch.stack([load_image(p) for p in paths[s]]).to(device)
        with autocast():
            feats.append(encoder(images).float().cpu())
        print(f"{s.stop}/{len(paths)}", flush=True)
    return torch.cat(feats)


@torch.no_grad()
def features_from_student(cfg, num, encoder, encoder_chunk, device, autocast) -> torch.Tensor:
    generator = build_generator(cfg.generator, device)
    prompts = PromptSource(cfg.data.prompts_file, cfg.train.seed)
    rng = torch.Generator().manual_seed(cfg.train.seed)
    feats = []
    for s in chunks(num, cfg.train.batch_size):
        n = s.stop - s.start
        cond = generator.encode_prompts(prompts.fixed(n, offset=s.start))
        noise = generator.sample_noise(n, device, rng)
        feats.append(
            forward_no_grad(
                generator, encoder, noise, cond,
                cfg.generator.chunk_size, cfg.generator.decode_chunk_size, encoder_chunk, autocast,
            )[2].cpu()
        )
        print(f"{s.stop}/{num}", flush=True)
    return torch.cat(feats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", choices=["folder", "student"], required=True)
    parser.add_argument("--encoder", choices=["train", "heldout"], default="train")
    parser.add_argument("--images-dir", help="for --source folder")
    parser.add_argument("--num", type=int, help="for --source student")
    parser.add_argument("--out", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = resolve_device(cfg.train.device)
    seed_everything(cfg.train.seed)
    encoder_cfg = cfg.encoder if args.encoder == "train" else cfg.eval.heldout_encoder
    if encoder_cfg is None:
        raise SystemExit("eval.heldout_encoder is not set in the config")
    encoder = build_encoder(encoder_cfg).to(device)
    autocast = make_autocast(device, cfg.train.autocast)

    if args.source == "folder":
        if not args.images_dir:
            raise SystemExit("--source folder needs --images-dir")
        feats = features_from_folder(args.images_dir, encoder, device, encoder_cfg.chunk_size, autocast)
    else:
        if not args.num:
            raise SystemExit("--source student needs --num")
        feats = features_from_student(cfg, args.num, encoder, encoder_cfg.chunk_size, device, autocast)

    save_features(args.out, feats, encoder.name, args.source)
    print(f"saved {tuple(feats.shape)} features ({encoder.name}) to {args.out}")


if __name__ == "__main__":
    main()
