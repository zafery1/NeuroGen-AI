"""ResNet18 for 1-channel brain MRI slices, 2 classes, trained from scratch.

``torchvision.models.resnet18(weights=None)``: random initialisation only. No
pretrained weights are ever loaded (``classifier.pretrained`` must be false, and
``load_config`` enforces it).

Stem choice (documented as the guide asks):

* ``conv1`` is replaced by a 1-input-channel conv, because the images are grayscale.
* For inputs up to 64 px (the core scope) the ImageNet stem (7×7 stride-2 conv +
  stride-2 max-pool) would shrink a 64×64 slice to 16×16 before ``layer1`` and to
  2×2 at ``layer4``. That throws away the spatial detail that small tumors need, and
  makes the Grad-CAM maps (computed at ``layer4``) a useless 2×2 blur. We therefore
  use a 3×3 stride-1 ``conv1`` and remove the max-pool (the usual CIFAR-style stem):
  ``layer4`` is then 8×8 at 64 px.
* For 128 px inputs the standard 7×7 stride-2 stem is kept (only with 1 input
  channel), which gives the same 8×8 ``layer4`` map at a similar compute cost.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision.models import resnet18

NUM_CLASSES = 2
SMALL_INPUT_MAX = 64


def uses_small_stem(cfg: dict[str, Any]) -> bool:
    """Whether the 3×3 stride-1 stem without max-pool is used for this config."""
    return int(cfg["project"]["image_size"]) <= SMALL_INPUT_MAX


def build_classifier(cfg: dict[str, Any]) -> nn.Module:
    """A randomly initialised ResNet18 with a 1-channel input and 2 output logits.

    Input ``float32 [B, 1, H, W]`` in ``[-1, 1]``; output logits ``[B, 2]``.
    """
    ccfg = cfg.get("classifier", {})
    if ccfg.get("pretrained", False):
        raise ValueError("classifier.pretrained must be false: every network is trained from scratch")
    if ccfg.get("architecture", "resnet18") != "resnet18":
        raise ValueError(f"Only resnet18 is supported, got {ccfg.get('architecture')!r}")

    model = resnet18(weights=None, num_classes=NUM_CLASSES)
    if uses_small_stem(cfg):
        model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    else:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # Same initialisation torchvision uses for its own conv layers.
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    return model
