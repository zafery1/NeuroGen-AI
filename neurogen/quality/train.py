"""PLACEHOLDER (Member 4): train the quality autoencoder on the permitted real training fraction."""

from __future__ import annotations

from typing import Any


def train_autoencoder(cfg: dict[str, Any]) -> str:
    """Train on subsample_train_patients(real, quality.real_fraction, subset_seed); call
    tracker.save_training_data(subset); select best.pt on real VAL reconstruction error. Return run_id."""
    raise NotImplementedError("Member 4: implement train_autoencoder")
