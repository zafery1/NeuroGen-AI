"""PLACEHOLDER (Member 1): raw dataset -> processed PNGs + split real manifest.

See docs/member1_data.md for the full specification.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_raw_index(cfg: dict[str, Any]) -> pd.DataFrame:
    """Scan ``paths.raw_dir`` and return one row per image with label and patient_id (if known)."""
    raise NotImplementedError("Member 1: implement build_raw_index")


def preprocess_image(path: str, image_size: int, cfg: dict[str, Any]):
    """Load, convert to grayscale, crop/pad, resize and intensity-normalise one image -> uint8 [H, W]."""
    raise NotImplementedError("Member 1: implement preprocess_image")


def run_preprocessing(cfg: dict[str, Any]) -> pd.DataFrame:
    """Full pipeline: index -> preprocess -> dedupe -> patient-level split -> write real manifest."""
    raise NotImplementedError("Member 1: implement run_preprocessing")
