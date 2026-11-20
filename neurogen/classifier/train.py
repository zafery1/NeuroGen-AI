"""PLACEHOLDER (Member 5): train one classifier for one (condition, real_fraction, seed)."""

from __future__ import annotations

from typing import Any


def train_classifier(cfg: dict[str, Any], condition: str, real_fraction: float, seed: int) -> dict[str, float]:
    """Train, select the best epoch on VALIDATION, evaluate once on TEST; return test metrics."""
    raise NotImplementedError("Member 5: implement train_classifier")
