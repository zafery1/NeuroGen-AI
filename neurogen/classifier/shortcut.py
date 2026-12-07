"""Slice-position shortcut checks (dataset report §5).

In LGG, tumors sit in the middle of each patient's slice stack, so a model can score
well from *where* a slice is rather than from tumor appearance. Two checks:

* **Band AUROC**: test AUROC measured only on mid-stack slices, whose relative position
  lies in ``classifier.position_band`` (default ``[0.3, 0.7]``). Position separates the
  classes much less there, so the band AUROC is closer to "real" tumor detection.
* **Position-only baseline**: a depth-3 decision tree that sees *only* the relative
  slice position. It is fitted on the same real training patients as the classifier
  (per fraction) and evaluated on the real test split. A CNN result is only meaningful
  where it clearly beats this baseline.

Relative position of a slice = ``(slice_num - first) / (last - first)``, where first and
last are that patient's lowest and highest ``slice_num`` in ``real.csv`` (0 = first kept
slice, 1 = last; empty slices dropped by preprocessing are not counted).
Each patient is in exactly one split, so this uses no information across splits.
When ``real.csv`` has no ``slice_num`` column (e.g. dummy data) these checks return NaN.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from neurogen.classifier.evaluate import compute_metrics
from neurogen.common.manifest import select_rows
from neurogen.common.splits import subsample_train_patients

SLICE_COLUMN = "slice_num"
DEFAULT_BAND = (0.3, 0.7)
BASELINE_DEPTH = 3


def has_slice_positions(real: pd.DataFrame) -> bool:
    return SLICE_COLUMN in real.columns and pd.to_numeric(real[SLICE_COLUMN], errors="coerce").notna().all()


def relative_position(real: pd.DataFrame) -> pd.Series:
    """Relative position in [0, 1] of every slice in its patient's stack, indexed by ``image_id``."""
    s = pd.to_numeric(real[SLICE_COLUMN])
    first = s.groupby(real["patient_id"]).transform("min")
    last = s.groupby(real["patient_id"]).transform("max")
    span = (last - first).replace(0, np.nan)
    pos = ((s - first) / span).fillna(0.5)
    return pd.Series(pos.to_numpy(), index=real["image_id"].to_numpy(), name="relative_position")


def band(cfg: dict[str, Any]) -> tuple[float, float]:
    lo, hi = cfg.get("classifier", {}).get("position_band", DEFAULT_BAND)
    return float(lo), float(hi)


def band_auroc(predictions: pd.DataFrame, positions: pd.Series, lo: float, hi: float) -> tuple[float, int]:
    """AUROC on the slices with ``lo <= position <= hi``. Returns ``(auroc, n_slices)``."""
    pos = positions.reindex(predictions["image_id"]).to_numpy()
    mask = (pos >= lo) & (pos <= hi)
    sub = predictions[mask]
    if len(sub) == 0 or sub["label"].nunique() < 2:
        return math.nan, int(len(sub))
    return float(roc_auc_score(sub["label"], sub["prob_tumor"])), int(len(sub))


def position_baseline(cfg: dict[str, Any], real: pd.DataFrame) -> pd.DataFrame:
    """Depth-3 tree on relative position only, one per real fraction; test metrics + band AUROC."""
    columns = ["real_fraction", "n_train", "test_f1", "test_auroc", "test_accuracy", "test_band_auroc",
               "n_test_band"]
    if not has_slice_positions(real):
        return pd.DataFrame(columns=columns)
    positions = relative_position(real)
    lo, hi = band(cfg)
    threshold = float(cfg["classifier"].get("decision_threshold", 0.5))
    test = select_rows(real, splits=["test"], sources=["real"])
    x_test = positions.reindex(test["image_id"]).to_numpy()[:, None]
    rows = []
    for fraction in cfg["experiments"]["real_fractions"]:
        train = subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])
        tree = DecisionTreeClassifier(max_depth=BASELINE_DEPTH, class_weight="balanced",
                                      random_state=cfg["project"]["seed"])
        tree.fit(positions.reindex(train["image_id"]).to_numpy()[:, None], train["label"].astype(int))
        prob = tree.predict_proba(x_test)[:, list(tree.classes_).index(1)]
        m = compute_metrics(test["label"].astype(int), prob, threshold)
        preds = pd.DataFrame({"image_id": test["image_id"].to_numpy(), "label": test["label"].astype(int).to_numpy(),
                              "prob_tumor": prob})
        b_auc, n_band = band_auroc(preds, positions, lo, hi)
        rows.append({"real_fraction": float(fraction), "n_train": len(train), "test_f1": m["f1"],
                     "test_auroc": m["auroc"], "test_accuracy": m["accuracy"], "test_band_auroc": b_auc,
                     "n_test_band": n_band})
    return pd.DataFrame(rows, columns=columns)
