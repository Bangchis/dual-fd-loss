"""Reading / writing images and feature files."""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def list_images(folder: str | Path) -> List[Path]:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no images ({', '.join(IMAGE_SUFFIXES)}) in {folder}")
    return paths


def load_image(path: str | Path) -> torch.Tensor:
    """(3, H, W) float tensor in [0, 1]."""
    from PIL import Image

    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    """image: (3, H, W) in [0, 1]."""
    from PIL import Image

    array = (image.detach().float().clamp(0, 1).cpu().permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def save_features(path: str | Path, features: torch.Tensor, encoder: str, source: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features.float().cpu(), "encoder": encoder, "source": source}, path)


def load_features(path: str | Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "features" not in data:
        raise KeyError(f"{path} is not a feature file")
    return data
