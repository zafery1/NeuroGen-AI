"""Member 4: quality metrics. Pure functions on arrays/tensors, no I/O, no pretrained networks.

* :func:`per_image_mse`          reconstruction error per image
* :func:`frechet_distance`       Frechet distance between two sets of latent vectors
                                 (our FID substitute; NOT comparable with published FID)
* :func:`array_hash`             exact pixel hash (same scheme as ``image_io.pixel_hash``)
* :func:`nearest_by_ssim`        most similar reference image by SSIM, shortlisted in latent space
* :func:`mean_pairwise_ssim`     intra-set diversity (lower = more diverse)

Images passed to the SSIM functions are ``uint8 [N, H, W]`` arrays, compared with
``data_range=255`` (scikit-image ``structural_similarity`` defaults otherwise).
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from skimage.metrics import structural_similarity


def per_image_mse(images: torch.Tensor, reconstructions: torch.Tensor) -> torch.Tensor:
    """Mean squared error per image, ``[B]``, for tensors ``[B, 1, H, W]`` in [-1, 1]."""
    if images.shape != reconstructions.shape:
        raise ValueError(f"Shape mismatch: {tuple(images.shape)} vs {tuple(reconstructions.shape)}")
    return (images - reconstructions).pow(2).flatten(1).mean(dim=1)


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    """Square root of a symmetric positive semi-definite matrix via eigendecomposition."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fitted to two sets of vectors ``[N, D]`` and ``[M, D]``.

    ``||mu_a - mu_b||^2 + Tr(S_a + S_b - 2 (S_a^1/2 S_b S_a^1/2)^1/2)``. The symmetric form
    keeps every matrix square root real. A set's distance to itself is ~0.

    Used on autoencoder latent vectors, so the value depends on our autoencoder and is
    only comparable between sets scored with the same autoencoder. It is not FID.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Expected [N, D] and [M, D], got {a.shape} and {b.shape}")
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Need at least two vectors per set")
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root_a = _sqrtm_psd(cov_a)
    cross = _sqrtm_psd(root_a @ cov_b @ root_a)
    value = float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a) + np.trace(cov_b) - 2.0 * np.trace(cross))
    return max(value, 0.0)  # tiny negative values are round-off


def array_hash(image: np.ndarray) -> str:
    """SHA-256 of a uint8 image's shape and pixels; equals ``image_io.pixel_hash`` of its PNG."""
    image = np.ascontiguousarray(image)
    h = hashlib.sha256(str(image.shape).encode())
    h.update(image.tobytes())
    return h.hexdigest()


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of two uint8 images (1 = identical)."""
    return float(structural_similarity(a, b, data_range=255))


def nearest_by_ssim(
    queries: np.ndarray,
    query_latents: np.ndarray,
    references: np.ndarray,
    reference_latents: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """For each query image, the reference image with the highest SSIM.

    Comparing every query with every reference is slow, so the ``top_k`` references closest
    in latent space (Euclidean) are shortlisted first and SSIM is computed only for those.

    Args:
        queries: ``uint8 [N, H, W]``; query_latents: ``[N, D]``.
        references: ``uint8 [M, H, W]``; reference_latents: ``[M, D]``.
        top_k: Shortlist size (capped at M).

    Returns:
        ``(max_ssim [N] float, index [N] int)`` where ``index`` points into ``references``.
    """
    if len(references) == 0:
        raise ValueError("No reference images to compare with")
    q = torch.as_tensor(np.asarray(query_latents, dtype=np.float32))
    r = torch.as_tensor(np.asarray(reference_latents, dtype=np.float32))
    k = min(top_k, len(references))
    shortlist = torch.cdist(q, r).topk(k, dim=1, largest=False).indices.numpy()  # [N, k]

    best = np.empty(len(queries), dtype=np.float64)
    index = np.empty(len(queries), dtype=np.int64)
    for i, candidates in enumerate(shortlist):
        scores = [ssim(queries[i], references[j]) for j in candidates]
        j = int(np.argmax(scores))
        best[i], index[i] = scores[j], candidates[j]
    return best, index


def mean_pairwise_ssim(images: np.ndarray, n_pairs: int, seed: int) -> float:
    """Average SSIM over ``n_pairs`` random pairs of different images (intra-set diversity).

    Lower means more diverse. Near 1 means the images are near-copies of each other
    (e.g. a mode-collapsed generator). Compare the synthetic value with real train's.
    """
    n = len(images)
    if n < 2:
        raise ValueError("Need at least two images")
    rng = np.random.default_rng(seed)
    first = rng.integers(0, n, size=n_pairs)
    second = (first + rng.integers(1, n, size=n_pairs)) % n  # never the same image
    return float(np.mean([ssim(images[i], images[j]) for i, j in zip(first, second)]))
