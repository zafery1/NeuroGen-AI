"""Shared pytest fixtures. No GPU and no real data are ever required."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from neurogen.common.config import load_config
from neurogen.common.dummy_data import make_dummy_dataset


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    """The real config.yaml, with every output path redirected into tmp_path."""
    config = load_config()
    config["paths"] = {k: str(tmp_path / v) for k, v in config["paths"].items()}
    return config


@pytest.fixture
def dummy_dataset(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    """20 patients x 3 dummy 64x64 grayscale images, split and with a valid manifest."""
    root = tmp_path / "dummy"
    df = make_dummy_dataset(root, image_size=64, n_patients=20, images_per_patient=3, seed=0)
    return root, df


@pytest.fixture(autouse=True)
def _reset_neurogen_logger():
    """Keep logging handlers from leaking between tests."""
    yield
    root = logging.getLogger("neurogen")
    for h in list(root.handlers):
        h.close()
        root.removeHandler(h)
    root.propagate = True  # so pytest's caplog keeps working in later tests
