"""PLACEHOLDER (Member 3): generate synthetic images + synthetic_diffusion_f<fraction>.csv manifest.

Implements the same ``generate`` signature as neurogen/gan/sample.py.
"""

from __future__ import annotations

from typing import Any

import torch


def generate(model: torch.nn.Module, labels: torch.Tensor, device: torch.device, seed: int) -> torch.Tensor:
    raise NotImplementedError("Member 3: implement generate")


def sample_to_manifest(cfg: dict[str, Any], checkpoint_path: str) -> str:
    raise NotImplementedError("Member 3: implement sample_to_manifest")
