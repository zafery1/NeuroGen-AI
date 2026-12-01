"""Tests for the conditional GAN models (Member 2). CPU only, tiny widths and batches."""

from __future__ import annotations

import copy

import pytest
import torch

from neurogen.gan.models import Discriminator, Generator, num_blocks


def _tiny(cfg: dict, image_size: int) -> dict:
    """The test config, shrunk so both networks build and run in milliseconds."""
    cfg = copy.deepcopy(cfg)
    cfg["project"]["image_size"] = image_size
    cfg["gan"].update(latent_dim=8, label_embedding_dim=4, generator_channels=4, discriminator_channels=4)
    return cfg


@pytest.mark.parametrize(("size", "blocks"), [(64, 4), (128, 5)])
def test_num_blocks_from_image_size(size: int, blocks: int) -> None:
    assert num_blocks(size) == blocks


@pytest.mark.parametrize("size", [0, 4, 100])
def test_num_blocks_rejects_bad_sizes(size: int) -> None:
    with pytest.raises(ValueError):
        num_blocks(size)


@pytest.mark.parametrize("size", [64, 128])
def test_generator_shape_and_range(cfg: dict, size: int) -> None:
    cfg = _tiny(cfg, size)
    torch.manual_seed(0)
    g = Generator(cfg)
    z = torch.randn(3, cfg["gan"]["latent_dim"])
    out = g(z, torch.tensor([0, 1, 0]))
    assert out.shape == (3, 1, size, size)
    assert out.dtype == torch.float32
    assert out.min() >= -1.0 and out.max() <= 1.0


@pytest.mark.parametrize("size", [64, 128])
def test_discriminator_returns_one_logit_per_image(cfg: dict, size: int) -> None:
    cfg = _tiny(cfg, size)
    d = Discriminator(cfg)
    out = d(torch.rand(3, 1, size, size) * 2 - 1, torch.tensor([0, 1, 1]))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_generator_output_depends_on_label(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    torch.manual_seed(0)
    g = Generator(cfg).eval()
    z = torch.randn(1, cfg["gan"]["latent_dim"]).repeat(2, 1)  # same noise, different labels
    with torch.no_grad():
        out = g(z, torch.tensor([0, 1]))
    assert not torch.allclose(out[0], out[1])


def test_discriminator_output_depends_on_label(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    torch.manual_seed(0)
    d = Discriminator(cfg).eval()
    x = (torch.rand(1, 1, 64, 64) * 2 - 1).repeat(2, 1, 1, 1)  # same image, different labels
    with torch.no_grad():
        out = d(x, torch.tensor([0, 1]))
    assert not torch.isclose(out[0], out[1])


def test_one_backward_step_reaches_every_parameter(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    g, d = Generator(cfg), Discriminator(cfg)
    labels = torch.tensor([0, 1, 0, 1])
    fake = g(torch.randn(4, cfg["gan"]["latent_dim"]), labels)
    d(fake, labels).mean().backward()
    for name, p in [*g.named_parameters(), *d.named_parameters()]:
        assert p.grad is not None, f"no gradient for {name}"
