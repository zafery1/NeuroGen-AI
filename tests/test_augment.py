"""Tests for neurogen.data.augment (CPU, tiny synthetic images)."""

from __future__ import annotations

import pickle

import pytest
import torch

from neurogen.common.seed import set_seed
from neurogen.data.augment import build_train_transform

BACKGROUND = -0.95  # LGG-like background: slightly above pure black


def _brain(size: int) -> torch.Tensor:
    """[1, H, W] image: noisy-free background with a bright disk in the middle."""
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    disk = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size * 0.35) ** 2
    img = torch.full((size, size), BACKGROUND)
    img[disk] = 0.3
    return img.unsqueeze(0)


@pytest.mark.parametrize("size", [64, 128])
def test_shape_dtype_and_range(cfg, size):
    t = build_train_transform(cfg)
    set_seed(0)
    for _ in range(10):
        out = t(_brain(size))
        assert out.shape == (1, size, size) and out.dtype == torch.float32
        assert out.min() >= -1.0 and out.max() <= 1.0


def test_reproducible_with_seed(cfg):
    t = build_train_transform(cfg)
    set_seed(123)
    a = torch.stack([t(_brain(64)) for _ in range(5)])
    set_seed(123)
    b = torch.stack([t(_brain(64)) for _ in range(5)])
    assert torch.equal(a, b)


def test_changes_the_image(cfg):
    t = build_train_transform(cfg)
    set_seed(0)
    assert sum(not torch.equal(t(_brain(64)), _brain(64)) for _ in range(10)) >= 8


def test_zero_settings_is_identity(cfg):
    cfg["data"]["traditional_aug"] = {"horizontal_flip_p": 0.0, "rotation_degrees": 0,
                                      "translate_fraction": 0.0, "brightness_jitter": 0.0}
    x = _brain(64)
    assert torch.equal(build_train_transform(cfg)(x), x)


def test_exposed_corners_match_background(cfg):
    """Rotation/shift must not leave black or gray seams in the corners."""
    cfg["data"]["traditional_aug"].update(horizontal_flip_p=0.0, brightness_jitter=0.0,
                                          rotation_degrees=10, translate_fraction=0.05)
    t = build_train_transform(cfg)
    set_seed(0)
    for _ in range(10):
        out = t(_brain(64))[0]
        corners = torch.cat([out[:6, :6].ravel(), out[:6, -6:].ravel(), out[-6:, :6].ravel(), out[-6:, -6:].ravel()])
        assert (corners - BACKGROUND).abs().max() < 1e-4


def test_brightness_keeps_background(cfg):
    cfg["data"]["traditional_aug"] = {"horizontal_flip_p": 0.0, "rotation_degrees": 0,
                                      "translate_fraction": 0.0, "brightness_jitter": 0.5}
    img = _brain(64)
    img[0, :4, :4] = -1.0  # pure black stays pure black under any brightness factor
    set_seed(0)
    out = build_train_transform(cfg)(img)
    assert torch.all(out[0, :4, :4] == -1.0)


def test_picklable_for_dataloader_workers(cfg):
    t = build_train_transform(cfg)
    assert isinstance(pickle.loads(pickle.dumps(t)), type(t))


def test_rejects_wrong_shape(cfg):
    with pytest.raises(ValueError):
        build_train_transform(cfg)(torch.zeros(64, 64))
