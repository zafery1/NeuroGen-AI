"""Reproducible, leakage-free train/val/test splitting.

Splitting is done at the **patient** level: every image of a patient goes to
the same split. Patients are stratified by a patient-level label (1 if the
patient has any tumor image, else 0) so both classes appear in every split.

If the dataset has no patient identifiers, call :func:`fill_missing_patient_ids`
first. Each image then becomes its own "patient", which reduces to an
image-level split. **Limitation:** consecutive slices or repeated scans of the
same person can then end up in different splits and inflate test scores.
Member 1 must report this in the dataset documentation and run the
near-duplicate check described in docs/member1_data.md.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from neurogen.common.manifest import SPLITS

logger = logging.getLogger(__name__)


def fill_missing_patient_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Give every row without a patient_id a unique pseudo-id ``img_<image_id>``.

    Returns:
        The updated copy and the number of rows that had no patient_id.
    """
    out = df.copy()
    pid = out["patient_id"].fillna("").astype(str).str.strip()
    missing = pid == ""
    out.loc[missing, "patient_id"] = "img_" + out.loc[missing, "image_id"].astype(str)
    n_missing = int(missing.sum())
    if n_missing:
        logger.warning(
            "%d image(s) have no patient_id; using image-level pseudo-ids. "
            "Patient-level leakage cannot be ruled out for these images.",
            n_missing,
        )
    return out, n_missing


def _allocate(n: int, ratios: dict[str, float]) -> dict[str, int]:
    """Split n items into train/val/test counts that sum to n."""
    n_val = int(round(n * ratios["val"]))
    n_test = int(round(n * ratios["test"]))
    n_train = max(n - n_val - n_test, 0)
    # Rounding can over-allocate for tiny n; shrink test then val.
    while n_train + n_val + n_test > n:
        if n_test > 0:
            n_test -= 1
        else:
            n_val -= 1
    return {"train": n_train, "val": n_val, "test": n_test}


def patient_level_split(
    df: pd.DataFrame,
    ratios: dict[str, float],
    seed: int,
    stratify: bool = True,
) -> pd.DataFrame:
    """Assign ``split`` to every row so that each patient is in exactly one split.

    The result depends only on the set of patient ids, their labels, the ratios
    and the seed — not on row order — so it is reproducible across machines.

    Args:
        df: Manifest of real images with non-empty ``patient_id``.
        ratios: ``{"train": 0.7, "val": 0.15, "test": 0.15}``.
        seed: Random seed.
        stratify: Stratify patients by patient-level label.

    Returns:
        A copy of ``df`` with the ``split`` column filled in.
    """
    if (df["source"] != "real").any():
        raise ValueError("patient_level_split only accepts real images; synthetic/augmented rows are always train")
    if (df["patient_id"].fillna("").astype(str).str.strip() == "").any():
        raise ValueError("Empty patient_id found; call fill_missing_patient_ids first")
    if abs(sum(ratios[s] for s in SPLITS) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")

    patient_label = df.groupby("patient_id")["label"].max().sort_index()
    groups = (
        [patient_label[patient_label == lab].index for lab in sorted(patient_label.unique())]
        if stratify
        else [patient_label.index]
    )

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for patients in groups:
        shuffled = rng.permutation(np.asarray(sorted(patients)))
        counts = _allocate(len(shuffled), ratios)
        start = 0
        for split in SPLITS:
            for pid in shuffled[start : start + counts[split]]:
                assignment[str(pid)] = split
            start += counts[split]

    out = df.copy()
    out["split"] = out["patient_id"].astype(str).map(assignment)
    return out


def subsample_train_patients(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Real TRAIN rows for a label-stratified fraction of training patients.

    Used to simulate data scarcity. Subsets are **nested**: for a fixed seed the
    patients selected at 0.1 are contained in those at 0.25, 0.5 and 1.0, so
    conditions differ only in how much data they get. Val/test rows are never
    returned. Each label group keeps at least one patient when ``fraction > 0``.
    Rows are sorted by ``image_id`` so the result does not depend on input order.

    Args:
        df: Manifest containing the real images (other rows are ignored).
        fraction: Share of training patients to keep, in ``(0, 1]``.
        seed: Subset seed (``experiments.subset_seed``), independent of the
            classifier seed so generators can be trained once per fraction.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    train = df[(df["source"] == "real") & (df["split"] == "train")]
    patient_label = train.groupby("patient_id")["label"].max().sort_index()

    rng = np.random.default_rng(seed)
    keep: set[str] = set()
    for lab in sorted(patient_label.unique()):
        patients = np.asarray(sorted(patient_label[patient_label == lab].index))
        order = rng.permutation(patients)  # same order for every fraction -> nested subsets
        n_keep = min(len(order), max(1, int(round(len(order) * fraction))))
        keep.update(str(p) for p in order[:n_keep])
    subset = train[train["patient_id"].astype(str).isin(keep)]
    # Canonical row order, so downstream DataLoaders see the same order regardless of input order.
    return subset.sort_values("image_id").reset_index(drop=True)


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Images and patients per split and label — include this table in reports."""
    images = df.pivot_table(index="split", columns="label", values="image_id", aggfunc="count", fill_value=0)
    images.columns = [f"images_label_{c}" for c in images.columns]
    images["images_total"] = images.sum(axis=1)
    images["patients"] = df.groupby("split")["patient_id"].nunique()
    return images.reindex([s for s in SPLITS if s in images.index])
