"""Classification metrics and prediction helpers.

Metrics use a **fixed** decision threshold (``classifier.decision_threshold``,
default 0.5). The threshold is never tuned, and in particular never on test data.
AUROC is threshold-free and uses the predicted tumor probability.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "auroc")


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Binary metrics with label 1 (tumor) as the positive class.

    Args:
        y_true: True labels (0/1).
        y_prob: Predicted probability of label 1.
        threshold: Predict 1 when ``y_prob >= threshold``.

    Returns:
        ``accuracy, precision, recall, f1, auroc`` and the confusion-matrix counts
        ``tn, fp, fn, tp``. Precision/recall/F1 are 0 when undefined (no predicted or no
        true positives). AUROC is NaN when only one class is present.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape or y_true.ndim != 1:
        raise ValueError(f"y_true and y_prob must be 1-D and the same length, got {y_true.shape} and {y_prob.shape}")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty set")
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else math.nan
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(auroc),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Run the model over a loader in eval mode.

    The loader's dataset may return ``(x, y)`` or ``(x, y, image_id)``.

    Returns:
        ``{"y_true", "y_prob", "image_ids", "loss"}``; ``loss`` is the mean
        ``criterion`` value (NaN without a criterion), ``image_ids`` may be empty.
    """
    model.eval()
    y_true, y_prob, ids = [], [], []
    total_loss, n = 0.0, 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        logits = model(x)
        if criterion is not None:
            total_loss += float(criterion(logits, y)) * len(y)
        n += len(y)
        y_prob.append(torch.softmax(logits, dim=1)[:, 1].float().cpu())
        y_true.append(y.cpu())
        if len(batch) > 2:
            ids.extend(batch[2])
    return {
        "y_true": torch.cat(y_true).numpy(),
        "y_prob": torch.cat(y_prob).numpy(),
        "image_ids": ids,
        "loss": total_loss / n if criterion is not None and n else math.nan,
    }


def predictions_frame(pred: dict[str, Any], threshold: float = 0.5) -> pd.DataFrame:
    """Per-image predictions as a table: ``image_id, label, prob_tumor, pred, correct``."""
    df = pd.DataFrame({
        "image_id": pred["image_ids"],
        "label": pred["y_true"].astype(int),
        "prob_tumor": pred["y_prob"],
    })
    df["pred"] = (df["prob_tumor"] >= threshold).astype(int)
    df["correct"] = df["pred"] == df["label"]
    return df
