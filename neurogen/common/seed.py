"""Reproducibility helpers.

Typical usage::

    set_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    loader = DataLoader(ds, shuffle=True, worker_init_fn=seed_worker,
                        generator=make_generator(cfg["project"]["seed"]))

Note: bitwise reproducibility is only guaranteed on the same hardware, backend
and library versions. MPS in particular has non-deterministic kernels; that is
why experiments are repeated over several seeds and reported as mean ± std.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA and MPS).

    Args:
        seed: The random seed.
        deterministic: If True, request deterministic algorithms (slower). Ops
            without a deterministic implementation emit a warning instead of failing.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # PYTHONHASHSEED is deliberately not set here: it only takes effect at interpreter
    # start-up, so setting it at runtime would give a false sense of reproducibility.

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 (signature required by DataLoader)
    """``worker_init_fn`` for DataLoader so each worker has reproducible NumPy/random state."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """A seeded CPU ``torch.Generator`` for DataLoader shuffling and sampling noise."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
