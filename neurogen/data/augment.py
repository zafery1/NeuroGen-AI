"""PLACEHOLDER (Member 1): traditional (non-generative) augmentation for the classifier.

Must operate on ``float32 [1, H, W]`` tensors in ``[-1, 1]`` and be applied on the
fly to TRAINING images only. See docs/member1_data.md.
"""

from __future__ import annotations

from typing import Any, Callable

import torch


def build_train_transform(cfg: dict[str, Any]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the training-time augmentation configured in ``data.traditional_aug``."""
    raise NotImplementedError("Member 1: implement build_train_transform")
