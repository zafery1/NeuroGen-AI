import numpy as np
import pytest
import torch
from PIL import Image

from neurogen.common.image_io import (
    load_grayscale,
    save_grayscale,
    save_tensor_batch,
    tensor_to_uint8,
    uint8_to_tensor,
)


def test_save_load_roundtrip(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    path = save_grayscale(img, tmp_path / "a" / "img.png")
    assert np.array_equal(load_grayscale(path), img)
    assert Image.open(path).mode == "L"


def test_rgb_is_converted_to_grayscale(tmp_path):
    Image.new("RGB", (32, 32), (255, 0, 0)).save(tmp_path / "rgb.png")
    out = load_grayscale(tmp_path / "rgb.png")
    assert out.shape == (32, 32) and out.dtype == np.uint8


def test_save_rejects_wrong_dtype_or_shape(tmp_path):
    with pytest.raises(ValueError):
        save_grayscale(np.zeros((8, 8), dtype=np.float32), tmp_path / "x.png")
    with pytest.raises(ValueError):
        save_grayscale(np.zeros((8, 8, 3), dtype=np.uint8), tmp_path / "x.png")


def test_tensor_convention_range_and_roundtrip():
    img = np.array([[0, 128, 255]], dtype=np.uint8)
    t = uint8_to_tensor(img)
    assert t.shape == (1, 1, 3) and t.dtype == torch.float32
    assert t.min().item() == -1.0 and t.max().item() == 1.0
    assert np.array_equal(tensor_to_uint8(t), img)


def test_tensor_to_uint8_clamps_out_of_range():
    out = tensor_to_uint8(torch.tensor([[-3.0, 0.0, 5.0]]))
    assert out.tolist() == [[0, 128, 255]]


def test_tensor_to_uint8_rejects_multichannel():
    with pytest.raises(ValueError):
        tensor_to_uint8(torch.zeros(3, 4, 4))


def test_save_tensor_batch(tmp_path):
    batch = torch.rand(3, 1, 16, 16) * 2 - 1
    paths = save_tensor_batch(batch, [tmp_path / f"{i}.png" for i in range(3)])
    assert all(p.exists() for p in paths)
    assert load_grayscale(paths[0]).shape == (16, 16)
    with pytest.raises(ValueError):
        save_tensor_batch(batch, [tmp_path / "only_one.png"])
