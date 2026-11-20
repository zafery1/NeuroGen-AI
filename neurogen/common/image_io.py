"""Grayscale image I/O and the project-wide tensor convention.

Convention (all models): ``float32`` tensors of shape ``[B, 1, H, W]`` with
values in ``[-1, 1]``. On disk: single-channel 8-bit PNG.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_grayscale(path: str | Path) -> np.ndarray:
    """Load an image as a ``uint8`` array of shape ``[H, W]`` (converted to grayscale if needed)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def save_grayscale(image: np.ndarray, path: str | Path) -> Path:
    """Save a ``uint8`` ``[H, W]`` array as a grayscale PNG (parent dirs are created)."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 [H, W] array, got {image.dtype} {image.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="L").save(path)
    return path


def pixel_hash(path: str | Path) -> str:
    """SHA-256 of the decoded grayscale pixels and shape.

    Identical for byte-different files with the same pixels (e.g. different PNG
    compression or metadata), so it detects true duplicates.
    """
    image = load_grayscale(path)
    h = hashlib.sha256(str(image.shape).encode())
    h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def uint8_to_tensor(image: np.ndarray) -> torch.Tensor:
    """``uint8 [H, W]`` -> ``float32 [1, H, W]`` in ``[-1, 1]``."""
    return torch.from_numpy(image.astype(np.float32) / 127.5 - 1.0).unsqueeze(0)


def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """``[1, H, W]`` or ``[H, W]`` tensor in ``[-1, 1]`` -> ``uint8 [H, W]`` (values are clamped)."""
    t = tensor.detach().float().cpu()
    if t.ndim == 3:
        if t.shape[0] != 1:
            raise ValueError(f"Expected a single channel, got shape {tuple(t.shape)}")
        t = t[0]
    if t.ndim != 2:
        raise ValueError(f"Expected [1, H, W] or [H, W], got shape {tuple(tensor.shape)}")
    return ((t.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).numpy()


def save_tensor_batch(batch: torch.Tensor, paths: list[str | Path]) -> list[Path]:
    """Save a ``[B, 1, H, W]`` batch in ``[-1, 1]`` as PNGs, one path per image."""
    if batch.ndim != 4 or batch.shape[1] != 1:
        raise ValueError(f"Expected [B, 1, H, W], got {tuple(batch.shape)}")
    if len(paths) != batch.shape[0]:
        raise ValueError(f"Got {batch.shape[0]} images but {len(paths)} paths")
    return [save_grayscale(tensor_to_uint8(img), p) for img, p in zip(batch, paths)]
