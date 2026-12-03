"""Logging and the diagnostics used to judge a run.

Three things are tracked on a FIXED set of (prompt, seed) pairs:
  * colour statistics (brightness, contrast, channel means, saturation), to see
    colour / brightness oscillation over training time;
  * an image grid, to see collapse by eye;
and, on a larger sample, Fréchet distances (training encoder and a held-out one).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict

import torch

_LUMA = (0.299, 0.587, 0.114)  # ITU-R BT.601 luma weights


def is_image_batch(x: torch.Tensor) -> bool:
    return x.dim() == 4 and x.shape[1] == 3


def color_stats(images: torch.Tensor) -> Dict[str, float]:
    """images: (B, 3, H, W) in [0, 1]."""
    images = images.float()
    weights = torch.tensor(_LUMA, device=images.device).view(1, 3, 1, 1)
    luma = (images * weights).sum(1)
    channel_means = images.mean(dim=(0, 2, 3))
    saturation = images.max(1).values - images.min(1).values
    return {
        "color/brightness": luma.mean().item(),
        "color/contrast": luma.std().item(),
        "color/red": channel_means[0].item(),
        "color/green": channel_means[1].item(),
        "color/blue": channel_means[2].item(),
        "color/saturation": saturation.mean().item(),
    }


def diversity_stats(feats: torch.Tensor) -> Dict[str, float]:
    """Spread of a feature population: mean pairwise distance (collapse -> 0)."""
    feats = feats.float()
    dists = torch.cdist(feats, feats)
    n = feats.shape[0]
    return {"diversity/mean_pairwise_dist": (dists.sum() / max(n * (n - 1), 1)).item()}


def within_group_stats(feats: torch.Tensor, group_size: int) -> Dict[str, float]:
    """Mean pairwise feature distance inside consecutive groups of ``group_size`` samples.

    With the fixed set laid out as [prompt 1 x seeds, prompt 2 x seeds, ...] this is the
    within-prompt diversity: it goes to 0 when the generator ignores the noise for a prompt.
    """
    groups = feats.float().view(-1, group_size, feats.shape[-1])
    dists = torch.cdist(groups, groups)  # (num_groups, group_size, group_size)
    pairs = group_size * (group_size - 1)
    return {"diversity/within_prompt_dist": (dists.sum(dim=(1, 2)) / pairs).mean().item()}


def save_image_grid(images: torch.Tensor, path: str | Path) -> None:
    """Save a (B, 3, H, W) batch in [0, 1] as one PNG grid."""
    from PIL import Image

    images = images.detach().float().clamp(0, 1).cpu()
    n, _, h, w = images.shape
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    grid = torch.zeros(3, rows * h, cols * w)
    for i, image in enumerate(images):
        r, c = divmod(i, cols)
        grid[:, r * h : (r + 1) * h, c * w : (c + 1) * w] = image
    array = (grid.permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


class JsonlLogger:
    """Appends one JSON object per call to <output_dir>/<name>.jsonl and echoes it."""

    def __init__(self, output_dir: str | Path, name: str, echo: bool = True):
        self.path = Path(output_dir) / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._start = time.time()

    def log(self, step: int, values: Dict[str, float]) -> None:
        record = {"step": step, "time": round(time.time() - self._start, 2), **values}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self.echo:
            shown = "  ".join(f"{k}={v:.4g}" for k, v in values.items())
            print(f"[{self.path.stem} {step:>6d}] {shown}", flush=True)
