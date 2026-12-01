"""Member 1: traditional (non-generative) augmentation for the classifier.

Operates on ``float32 [1, H, W]`` tensors in ``[-1, 1]`` (the project tensor
convention) and is applied on the fly to TRAINING images only. Never use it on
validation or test data. See docs/member1_data.md.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode



def _border_value(image: torch.Tensor) -> float:
    """Median of the outermost pixel ring: the image's own background level.

    Used to fill corners exposed by rotation/shift. LGG background is faint noise
    slightly above black, so filling with pure black (-1) would leave a visible seam.
    """
    img = image[0]
    border = torch.cat([img[0], img[-1], img[1:-1, 0], img[1:-1, -1]])
    return float(border.median())


class TrainTransform:
    """Random horizontal flip, small rotation, small shift and brightness jitter.

    All randomness comes from torch's global RNG, so results are reproducible
    after ``neurogen.common.seed.set_seed``. A class rather than a closure, so
    DataLoader workers can pickle it.

    Args:
        horizontal_flip_p: Probability of a left-right flip.
        rotation_degrees: Rotation angle drawn uniformly from ``[-d, d]``.
        translate_fraction: Shift in x and y, each drawn from ``[-f, f]`` times the image size.
        brightness_jitter: Brightness factor drawn from ``[1 - b, 1 + b]``.
    """

    def __init__(
        self,
        horizontal_flip_p: float,
        rotation_degrees: float,
        translate_fraction: float,
        brightness_jitter: float,
    ) -> None:
        self.horizontal_flip_p = horizontal_flip_p
        self.rotation_degrees = rotation_degrees
        self.translate_fraction = translate_fraction
        self.brightness_jitter = brightness_jitter

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return float(torch.empty(1).uniform_(low, high))

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 3 or image.shape[0] != 1:
            raise ValueError(f"Expected [1, H, W], got {tuple(image.shape)}")
        _, h, w = image.shape
        out = image

        # 1. flip (brains are roughly left-right symmetric; never flip up-down)
        if float(torch.rand(1)) < self.horizontal_flip_p:
            out = TF.hflip(out)

        # 2. rotation + shift in one resampling step; exposed corners get the image's own background level
        angle = self._uniform(-self.rotation_degrees, self.rotation_degrees)
        max_dx = self.translate_fraction * w
        max_dy = self.translate_fraction * h
        dx = int(round(self._uniform(-max_dx, max_dx)))
        dy = int(round(self._uniform(-max_dy, max_dy)))
        if angle != 0.0 or dx != 0 or dy != 0:
            # Shift so the background sits at 0 first: bilinear resampling blends in zeros
            # from outside the image, which would otherwise show up as a lighter seam.
            background = _border_value(out)
            out = TF.affine(
                out - background, angle=angle, translate=[dx, dy], scale=1.0, shear=[0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR, fill=[0.0],
            ) + background

        # 3. brightness: scale intensities in [0, 1] space so black background stays black
        factor = self._uniform(1.0 - self.brightness_jitter, 1.0 + self.brightness_jitter)
        if not math.isclose(factor, 1.0):
            out = ((out + 1.0) / 2.0 * factor).clamp(0.0, 1.0) * 2.0 - 1.0

        return out.clamp(-1.0, 1.0)


def build_train_transform(cfg: dict[str, Any]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the training-time augmentation configured in ``data.traditional_aug``.

    For TRAINING images only. Input and output: ``float32 [1, H, W]`` in ``[-1, 1]``.
    """
    aug = cfg["data"]["traditional_aug"]
    return TrainTransform(
        horizontal_flip_p=aug["horizontal_flip_p"],
        rotation_degrees=aug["rotation_degrees"],
        translate_fraction=aug["translate_fraction"],
        brightness_jitter=aug["brightness_jitter"],
    )
