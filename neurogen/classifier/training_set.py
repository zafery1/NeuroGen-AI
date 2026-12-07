"""Build the training set for one classifier run (condition, real_fraction, seed).

Follows the protocol in :mod:`neurogen.common.experiment_design` exactly
(``tests/test_smoke_pipeline.py`` is the shared reference):

1. ``real_subset = subsample_train_patients(real, fraction, experiments.subset_seed)``:
   nested, and identical for every condition and classifier seed.
2. ``counts = added_image_counts(real_subset, experiments.synthetic_to_real_ratio)``:
   the same per-label counts for every augmentation condition.
3. Added images by condition:

   * ``real_only``: none.
   * ``real_traditional_aug``: ``sample_added_rows(real_subset, counts, seed)``, loaded a
     second time **with** ``build_train_transform(cfg)``. The original real images are
     never augmented.
   * ``real_gan`` / ``real_diffusion``: ``sample_added_rows(pool, counts, seed)`` with
     ``pool = load_condition_pool(cfg, condition, fraction)``.
   * ``*_filtered``: the same, from the ``passed`` rows of the same generator run.

4. Provenance, before any synthetic row is used. These errors are never caught:

   * ``assert_synthetic_within_patients(pool, real_subset["patient_id"], cfg)``
   * filtered conditions: ``assert_run_within_patients(cfg, "quality", ae_run_id, ...)``

5. ``combine_manifests([real_subset, added])`` validates synthetic conditions.

Which autoencoder scored a manifest
-----------------------------------
``data_contracts.md`` does not (yet) name the column, so :func:`find_autoencoder_run`
looks for it in this order and fails closed if it finds nothing:

1. a ``quality_run_id`` column in the scored manifest (one unique non-empty value).
2. otherwise the most recent ``<runs_dir>/quality/quality_*_train_f<fraction>`` run
   that has a ``training_data.csv`` (the run naming from data_contracts.md §7).

Either way ``assert_run_within_patients`` then proves the autoencoder saw only the
classifier's patients.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from torch.utils.data import ConcatDataset, Dataset

from neurogen.common.config import REPO_ROOT, resolve_path
from neurogen.common.dataset import ManifestDataset
from neurogen.common.experiment_design import (
    CONDITION_SOURCES,
    added_image_counts,
    load_condition_pool,
    sample_added_rows,
)
from neurogen.common.manifest import LABELS, combine_manifests, select_rows
from neurogen.common.provenance import (
    TRAINING_DATA_FILE,
    ProvenanceError,
    assert_run_within_patients,
    assert_synthetic_within_patients,
)
from neurogen.common.splits import subsample_train_patients
from neurogen.data.augment import build_train_transform

QUALITY_RUN_COLUMN = "quality_run_id"


@dataclass
class TrainingSetPlan:
    """Everything that defines one run's training data (no images loaded yet)."""

    condition: str
    real_fraction: float
    seed: int
    real_subset: pd.DataFrame
    counts: dict[int, int]
    added: pd.DataFrame | None
    augment_added: bool = False
    generation_run_ids: list[str] = field(default_factory=list)
    autoencoder_run_id: str = ""

    @property
    def n_real_train(self) -> int:
        return len(self.real_subset)

    def n_added(self, label: int) -> int:
        if self.added is None:
            return 0
        return int((self.added["label"].astype(int) == label).sum())

    def summary(self) -> dict[str, Any]:
        """The columns of experiments.csv that describe the training data."""
        return {
            "n_real_train": self.n_real_train,
            "n_real_patients": int(self.real_subset["patient_id"].nunique()),
            **{f"n_added_label_{lab}": self.n_added(lab) for lab in LABELS},
            "generation_run_id": ";".join(self.generation_run_ids),
            "autoencoder_run_id": self.autoencoder_run_id,
        }


def find_autoencoder_run(
    cfg: dict[str, Any], pool: pd.DataFrame, fraction: float, root: str | Path = REPO_ROOT
) -> str:
    """The run id of the quality autoencoder that scored ``pool`` (see module docstring)."""
    if QUALITY_RUN_COLUMN in pool.columns:
        ids = sorted({str(v) for v in pool[QUALITY_RUN_COLUMN] if str(v).strip()})
        if len(ids) > 1:
            raise ProvenanceError(f"Scored manifest names several autoencoder runs: {ids}")
        if ids:
            return ids[0]
    quality_dir = resolve_path(cfg, "runs_dir", root) / "quality"
    candidates = sorted(
        (p for p in quality_dir.glob(f"quality_*_train_f{fraction:g}") if (p / TRAINING_DATA_FILE).is_file()),
        key=lambda p: p.name,
    )
    if not candidates:
        raise ProvenanceError(
            f"Cannot tell which quality autoencoder filtered the real_fraction={fraction:g} manifest: "
            f"no '{QUALITY_RUN_COLUMN}' column and no {quality_dir}/quality_*_train_f{fraction:g} run with "
            f"{TRAINING_DATA_FILE}. Train it with: python scripts/train_autoencoder.py "
            f"--set quality.real_fraction={fraction:g}"
        )
    return candidates[-1].name


def plan_training_set(
    cfg: dict[str, Any],
    real: pd.DataFrame,
    condition: str,
    real_fraction: float,
    seed: int,
    root: str | Path = REPO_ROOT,
) -> TrainingSetPlan:
    """Decide which rows one run trains on, running every provenance check.

    Raises (never caught here): ``MissingManifestError``, ``InsufficientImagesError``,
    ``ProvenanceError``, ``ManifestValidationError``.
    """
    if condition not in CONDITION_SOURCES:
        raise ValueError(f"Unknown condition {condition!r}")
    exp = cfg["experiments"]
    real_subset = subsample_train_patients(real, real_fraction, exp["subset_seed"])
    counts = added_image_counts(real_subset, exp["synthetic_to_real_ratio"])
    plan = TrainingSetPlan(condition, float(real_fraction), int(seed), real_subset, counts, added=None)

    source, needs_qa = CONDITION_SOURCES[condition]
    if source is None:
        return plan
    if source == "traditional_aug":
        plan.added = sample_added_rows(real_subset, counts, seed)
        plan.augment_added = True
        return plan

    pool = load_condition_pool(cfg, condition, real_fraction, root=root)
    allowed = real_subset["patient_id"]
    # 1. the generator(s) behind every row this condition may draw from
    assert_synthetic_within_patients(pool, allowed, cfg)
    # 2. the autoencoder that decided which rows passed
    if needs_qa:
        plan.autoencoder_run_id = find_autoencoder_run(cfg, pool, real_fraction, root)
        assert_run_within_patients(cfg, "quality", plan.autoencoder_run_id, allowed)
    added = sample_added_rows(pool, counts, seed)
    combine_manifests([real_subset, added])  # no duplicates, synthetic rows in train only
    plan.added = added
    plan.generation_run_ids = sorted(set(added["generation_run_id"].astype(str)))
    return plan


def build_dataset(cfg: dict[str, Any], plan: TrainingSetPlan, root: str | Path = REPO_ROOT) -> Dataset:
    """The training ``Dataset`` for a plan: real subset, plus the added images if any."""
    size = cfg["project"]["image_size"]
    base = ManifestDataset(plan.real_subset, size, root=root)
    if plan.added is None:
        return base
    transform = build_train_transform(cfg) if plan.augment_added else None
    return ConcatDataset([base, ManifestDataset(plan.added, size, root=root, transform=transform)])


def build_eval_dataset(
    cfg: dict[str, Any], real: pd.DataFrame, split: str, root: str | Path = REPO_ROOT, return_ids: bool = False
) -> ManifestDataset:
    """The full real ``val`` or ``test`` split: real images only, identical for every run."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    rows = select_rows(real, splits=[split], sources=["real"])
    return ManifestDataset(rows, cfg["project"]["image_size"], root=root, return_ids=return_ids)
