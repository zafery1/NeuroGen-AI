"""PLACEHOLDER (Member 4): convolutional autoencoder trained on REAL TRAIN images.

Interface:
    ConvAutoencoder(cfg).encode(x: [B, 1, H, W]) -> [B, latent_dim]
    ConvAutoencoder(cfg)(x) -> reconstruction [B, 1, H, W] in [-1, 1]
"""
