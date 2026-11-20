"""Provenance of synthetic images: which real patients trained the generator?

Why this exists: in the data-scarcity experiments, a classifier trained on a
10% subset of real patients must not receive synthetic images from a generator
that saw the other 90%. Otherwise information from "unavailable" real data
leaks in through the generator and the comparison is unfair.

Mechanism:

1. A generator training run saves the exact manifest it trained on to
   ``<run_dir>/training_data.csv`` (``RunTracker.save_training_data``).
2. The sampling run copies that file into its own run dir
   (``RunTracker.inherit_training_data``). Its ``run_id`` is the
   ``generation_run_id`` written into the synthetic manifest.
3. Before training a classifier, Member 5 calls
   :func:`assert_synthetic_within_patients` with the real patients selected for
   that fraction. It fails if any synthetic image comes from a generator that
   saw other patients, or if provenance is missing (fail closed).
4. The quality autoencoder is covered the same way: its training run saves
   ``training_data.csv`` and :func:`assert_run_within_patients` checks it
   (Member 4 before filtering, Member 5 before a ``*_filtered`` condition).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from neurogen.common.config import resolve_path
from neurogen.common.manifest import (
    SYNTHETIC_SOURCES,
    ManifestValidationError,
    assert_generative_training_set,
    read_manifest,
)

TRAINING_DATA_FILE = "training_data.csv"


class ProvenanceError(ManifestValidationError):
    """Synthetic images whose generator training data is unknown or not allowed."""


def training_data_path(cfg: dict[str, Any], component: str, run_id: str, runs_dir: str | Path | None = None) -> Path:
    base = Path(runs_dir) if runs_dir is not None else resolve_path(cfg, "runs_dir")
    return base / component / run_id / TRAINING_DATA_FILE


def load_generator_training_data(
    cfg: dict[str, Any], component: str, run_id: str, runs_dir: str | Path | None = None
) -> pd.DataFrame:
    """The real-train manifest a generation run's model was trained on."""
    path = training_data_path(cfg, component, run_id, runs_dir)
    if not path.is_file():
        raise ProvenanceError(
            f"No {TRAINING_DATA_FILE} for {component} run {run_id!r} at {path}; "
            "cannot prove which real patients the generator saw"
        )
    df = read_manifest(path)
    assert_generative_training_set(df)
    return df


def assert_run_within_patients(
    cfg: dict[str, Any],
    component: str,
    run_id: str,
    allowed_patient_ids: Iterable[str],
    runs_dir: str | Path | None = None,
) -> None:
    """Fail unless the given run (any component, e.g. the QA autoencoder) trained only on allowed patients."""
    seen = set(load_generator_training_data(cfg, component, run_id, runs_dir)["patient_id"].astype(str))
    extra = seen - set(map(str, allowed_patient_ids))
    if extra:
        raise ProvenanceError(
            f"{component} run {run_id!r} was trained on {len(extra)} real patient(s) outside the "
            f"allowed training subset, e.g. {sorted(extra)[:3]}"
        )


def assert_synthetic_within_patients(
    synthetic: pd.DataFrame,
    allowed_patient_ids: Iterable[str],
    cfg: dict[str, Any],
    runs_dir: str | Path | None = None,
) -> None:
    """Fail unless every synthetic image's generator trained only on ``allowed_patient_ids``.

    Args:
        synthetic: Manifest rows to check (non-synthetic rows are ignored).
        allowed_patient_ids: Real training patients available in this experiment
            (e.g. ``subsample_train_patients(...)["patient_id"]``).
        cfg: Config (for ``paths.runs_dir``).
        runs_dir: Optional override of the runs directory (tests).

    Raises:
        ProvenanceError: listing every offending generation run.
    """
    allowed = set(map(str, allowed_patient_ids))
    rows = synthetic[synthetic["source"].isin(SYNTHETIC_SOURCES)]
    problems: list[str] = []
    for (source, run_id), _ in rows.groupby(["source", "generation_run_id"]):
        try:
            assert_run_within_patients(cfg, source, run_id, allowed, runs_dir)
        except ProvenanceError as exc:
            problems.append(str(exc))
    if problems:
        raise ProvenanceError("Synthetic data leakage:\n  - " + "\n  - ".join(problems))
