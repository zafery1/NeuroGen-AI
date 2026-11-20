"""Device selection shared by all training and inference code."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def get_device(preference: str = "auto") -> torch.device:
    """Return the torch device to use.

    Args:
        preference: ``"auto"`` picks CUDA, then Apple MPS, then CPU.
            ``"cuda"``, ``"mps"`` or ``"cpu"`` request a specific backend; if it is
            unavailable a warning is logged and CPU is used instead, so that code
            written on one machine still runs on another.

    Returns:
        A ``torch.device``.
    """
    preference = preference.lower()
    if preference not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unknown device preference: {preference!r}")

    if preference in {"auto", "cuda"} and torch.cuda.is_available():
        device = torch.device("cuda")
    elif preference in {"auto", "mps"} and _mps_available():
        device = torch.device("mps")
    else:
        if preference in {"cuda", "mps"}:
            logger.warning("Requested device %r is not available; falling back to CPU.", preference)
        device = torch.device("cpu")

    logger.info("Using device: %s", device)
    return device
