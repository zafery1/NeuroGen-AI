"""Member 2: conditional DCGAN generator and projection discriminator.

Interface (supports ``project.image_size`` 64 and 128 through config alone):
    Generator(cfg)(z: [B, latent_dim], labels: [B] long) -> [B, 1, H, W] in [-1, 1] (tanh)
    Discriminator(cfg)(images: [B, 1, H, W], labels: [B] long) -> [B] logits

Both networks start from a 4x4 feature map and use ``n_blocks = log2(image_size) - 2``
resolution-doubling (G) or halving (D) blocks: 4 blocks at 64 px, 5 at 128 px.

Design choices:
    * Generator: the label is embedded (``gan.label_embedding_dim``) and concatenated
      with the noise vector, then projected to a 4x4 map and upsampled with
      ConvTranspose2d + BatchNorm + ReLU (DCGAN).
    * Discriminator: spectral norm on every layer and no BatchNorm, so it stays stable
      with small batches (e.g. the 25 % data fraction). The label enters through a
      projection term (Miyato & Koyama, 2018): ``logit = w.h + embed(label).h``.

All weights are randomly initialised; no pretrained weights are used.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn.utils import spectral_norm

from neurogen.common.manifest import LABEL_NAMES

NUM_CLASSES = len(LABEL_NAMES)
MAX_CHANNEL_MULT = 8  # caps the widest layer at 8x the base width (keeps 128 px affordable)


def num_blocks(image_size: int) -> int:
    """Number of up/down-sampling blocks between a 4x4 map and ``image_size``."""
    n = math.log2(image_size)
    if image_size < 8 or not n.is_integer():
        raise ValueError(f"image_size must be a power of two >= 8, got {image_size}")
    return int(n) - 2


def _channel_mults(n_blocks: int) -> list[int]:
    """Width multipliers from the 4x4 end to the full-resolution end, e.g. [8, 8, 4, 2, 1]."""
    return [min(2 ** i, MAX_CHANNEL_MULT) for i in reversed(range(n_blocks))]


def _dcgan_init(module: nn.Module) -> None:
    """DCGAN initialisation: N(0, 0.02) for conv/linear weights, N(1, 0.02) for BatchNorm."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class Generator(nn.Module):
    """Class-conditional DCGAN generator.

    Args:
        cfg: Loaded config. Uses ``project.image_size`` and ``gan.latent_dim``,
            ``gan.label_embedding_dim``, ``gan.generator_channels``.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        gan = cfg["gan"]
        self.image_size = cfg["project"]["image_size"]
        self.latent_dim = gan["latent_dim"]
        base = gan["generator_channels"]
        mults = _channel_mults(num_blocks(self.image_size))

        self.label_embedding = nn.Embedding(NUM_CLASSES, gan["label_embedding_dim"])
        self.start_channels = base * mults[0]
        self.project = nn.Sequential(
            nn.Linear(self.latent_dim + gan["label_embedding_dim"], self.start_channels * 4 * 4, bias=False),
            nn.BatchNorm1d(self.start_channels * 4 * 4),
            nn.ReLU(inplace=True),
        )

        blocks: list[nn.Module] = []
        for i, mult in enumerate(mults):
            in_ch = base * mult
            if i == len(mults) - 1:  # last block: to one grayscale channel
                blocks += [nn.ConvTranspose2d(in_ch, 1, 4, 2, 1), nn.Tanh()]
            else:
                out_ch = base * mults[i + 1]
                blocks += [
                    nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
        self.blocks = nn.Sequential(*blocks)
        self.apply(_dcgan_init)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Map noise ``[B, latent_dim]`` and labels ``[B]`` to images ``[B, 1, H, W]`` in [-1, 1]."""
        x = torch.cat([z, self.label_embedding(labels)], dim=1)
        x = self.project(x).view(-1, self.start_channels, 4, 4)
        return self.blocks(x)


class Discriminator(nn.Module):
    """Class-conditional projection discriminator with spectral normalisation.

    Args:
        cfg: Loaded config. Uses ``project.image_size`` and ``gan.discriminator_channels``.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        base = cfg["gan"]["discriminator_channels"]
        mults = list(reversed(_channel_mults(num_blocks(cfg["project"]["image_size"]))))  # e.g. [1, 2, 4, 8]

        layers: list[nn.Module] = []
        in_ch = 1
        for mult in mults:
            out_ch = base * mult
            layers += [spectral_norm(nn.Conv2d(in_ch, out_ch, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True)]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)  # -> [B, in_ch, 4, 4]
        self.feature_dim = in_ch
        self.linear = spectral_norm(nn.Linear(in_ch, 1))
        self.label_projection = spectral_norm(nn.Embedding(NUM_CLASSES, in_ch))

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return one real/fake logit per image: ``[B]``."""
        h = self.features(images).sum(dim=(2, 3))  # global sum pooling -> [B, feature_dim]
        logit = self.linear(h).squeeze(1)
        return logit + (self.label_projection(labels) * h).sum(dim=1)