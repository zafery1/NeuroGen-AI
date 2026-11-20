"""PLACEHOLDER (Member 2): conditional generator and discriminator.

Interface (must support image_size 64 and 128 from config):
    Generator(cfg)(z: [B, latent_dim], labels: [B] long) -> [B, 1, H, W] in [-1, 1] (tanh)
    Discriminator(cfg)(images: [B, 1, H, W], labels: [B] long) -> [B] logits
"""
