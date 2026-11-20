"""PLACEHOLDER (Member 2): generate synthetic images + synthetic_gan_f<fraction>.csv manifest.

Shared generator interface (Member 3 implements the same signature):

    generate(model, labels: torch.Tensor, device: torch.device, seed: int) -> torch.Tensor
        returns [B, 1, H, W] float32 in [-1, 1], one image per label.
"""

from __future__ import annotations

from typing import Any

import torch


def generate(model: torch.nn.Module, labels: torch.Tensor, device: torch.device, seed: int) -> torch.Tensor:
    raise NotImplementedError("Member 2: implement generate")


def sample_to_manifest(cfg: dict[str, Any], checkpoint_path: str) -> str:
    """Write samples_per_class images per label + manifest; return the sampling run_id."""
    raise NotImplementedError("Member 2: implement sample_to_manifest")
