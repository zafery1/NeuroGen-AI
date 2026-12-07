"""Member 4: convolutional autoencoder trained from scratch on REAL TRAIN images.

Interface (supports ``project.image_size`` 64 and 128 through config alone):
    ConvAutoencoder(cfg).encode(x: [B, 1, H, W]) -> [B, latent_dim]
    ConvAutoencoder(cfg)(x) -> reconstruction [B, 1, H, W] in [-1, 1]

What it is used for (see ``neurogen.quality.filter``):
    * reconstruction error: an image unlike the real training slices reconstructs badly;
    * latent vectors: a learned 128-number summary of each image, used to shortlist the
      nearest real training images for SSIM and for the latent Frechet distance
      (our FID substitute: FID needs a pretrained Inception network, which the project forbids).

Architecture: ``n_blocks = log2(image_size) - 2`` strided Conv2d blocks take the image
down to 4x4, a linear layer maps it to ``quality.latent_dim`` numbers, and a mirrored
decoder (ConvTranspose2d) maps it back. No pretrained weights.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

MAX_CHANNEL_MULT = 8  # widest layer = 8 x quality.base_channels


def num_blocks(image_size: int) -> int:
    """Strided blocks between ``image_size`` and a 4x4 map: 4 at 64 px, 5 at 128 px."""
    n = math.log2(image_size)
    if image_size < 8 or not n.is_integer():
        raise ValueError(f"image_size must be a power of two >= 8, got {image_size}")
    return int(n) - 2


class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder with a ``quality.latent_dim`` bottleneck.

    Args:
        cfg: Loaded config. Uses ``project.image_size``, ``quality.latent_dim`` and
            ``quality.base_channels``.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        q = cfg["quality"]
        self.latent_dim = q["latent_dim"]
        base = q["base_channels"]
        n = num_blocks(cfg["project"]["image_size"])
        widths = [base * min(2 ** i, MAX_CHANNEL_MULT) for i in range(n)]  # e.g. [32, 64, 128, 256]
        self.bottleneck_channels = widths[-1]

        enc: list[nn.Module] = []
        in_ch = 1
        for w in widths:
            enc += [nn.Conv2d(in_ch, w, 4, 2, 1, bias=False), nn.BatchNorm2d(w), nn.LeakyReLU(0.2, inplace=True)]
            in_ch = w
        self.encoder = nn.Sequential(*enc)
        self.to_latent = nn.Linear(widths[-1] * 4 * 4, self.latent_dim)

        self.from_latent = nn.Linear(self.latent_dim, widths[-1] * 4 * 4)
        dec: list[nn.Module] = []
        rev = list(reversed(widths))  # e.g. [256, 128, 64, 32]
        for i, w in enumerate(rev):
            if i == len(rev) - 1:
                dec += [nn.ConvTranspose2d(w, 1, 4, 2, 1), nn.Tanh()]
            else:
                dec += [nn.ConvTranspose2d(w, rev[i + 1], 4, 2, 1, bias=False),
                        nn.BatchNorm2d(rev[i + 1]), nn.ReLU(inplace=True)]
        self.decoder = nn.Sequential(*dec)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Images ``[B, 1, H, W]`` in [-1, 1] -> latent vectors ``[B, latent_dim]``."""
        return self.to_latent(self.encoder(x).flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent vectors ``[B, latent_dim]`` -> images ``[B, 1, H, W]`` in [-1, 1]."""
        h = self.from_latent(z).view(-1, self.bottleneck_channels, 4, 4)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct ``x``: ``decode(encode(x))``."""
        return self.decode(self.encode(x))
