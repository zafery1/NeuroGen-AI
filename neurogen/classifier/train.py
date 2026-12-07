"""Train one classifier for one (condition, real_fraction, seed).

Protocol (identical for every condition; only the added images differ):

* ResNet18 from scratch (:func:`neurogen.classifier.model.build_classifier`).
* Cross-entropy, with inverse-frequency class weights computed on **this run's
  training set** (the data is imbalanced).
* AdamW (``classifier.lr``, ``classifier.weight_decay``).
* After every epoch, evaluate on the real **validation** split. ``best.pt`` is the epoch
  with the highest ``val_f1``. Stop after
  ``classifier.early_stopping_patience`` epochs without improvement.
* Then load ``best.pt`` and evaluate on the real **test** split exactly once. The test
  set is not touched before this point.

Every run gets a ``RunTracker`` directory ``outputs/runs/classifier/<run_id>/`` with
the config, metrics (TensorBoard + ``metrics.csv``), ``checkpoints/best.pt``, the added
rows (``added_images.csv``) and the per-image test predictions (``test_predictions.csv``).
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from neurogen.classifier.evaluate import compute_metrics, predict, predictions_frame
from neurogen.classifier.model import build_classifier
from neurogen.classifier.shortcut import band, band_auroc, has_slice_positions, relative_position
from neurogen.classifier.training_set import (
    TrainingSetPlan,
    build_dataset,
    build_eval_dataset,
    plan_training_set,
)
from neurogen.common.config import REPO_ROOT, manifest_path
from neurogen.common.device import get_device
from neurogen.common.manifest import read_manifest, write_manifest
from neurogen.common.seed import make_generator, seed_worker, set_seed
from neurogen.common.tracking import RunTracker, load_checkpoint

logger = logging.getLogger(__name__)

TEST_PREDICTIONS_FILE = "test_predictions.csv"
ADDED_IMAGES_FILE = "added_images.csv"


def run_config(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """A copy of ``cfg`` with ``project.seed`` set to the classifier seed."""
    out = copy.deepcopy(cfg)
    out["project"]["seed"] = int(seed)
    return out


def dataset_labels(ds: Dataset) -> list[int]:
    """Labels of a ManifestDataset or a ConcatDataset of them, without loading images."""
    if hasattr(ds, "datasets"):
        return [lab for sub in ds.datasets for lab in dataset_labels(sub)]
    return list(ds.labels)


def class_weights(labels: list[int]) -> torch.Tensor | None:
    """Inverse-frequency weights ``n / (2 * n_label)``; ``None`` if a class is missing."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2).astype(float)
    if (counts == 0).any():
        logger.warning("A class is missing from the training set (%s); class weights disabled", counts)
        return None
    return torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)


def _loader(ds: Dataset, cfg: dict[str, Any], shuffle: bool, seed: int) -> DataLoader:
    ccfg = cfg["classifier"]
    return DataLoader(
        ds,
        batch_size=ccfg["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["project"]["num_workers"],
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )


def train_classifier(
    cfg: dict[str, Any],
    condition: str,
    real_fraction: float,
    seed: int,
    root: str | Path = REPO_ROOT,
    real: pd.DataFrame | None = None,
    plan: TrainingSetPlan | None = None,
) -> dict[str, Any]:
    """Train, select the best epoch on VALIDATION, evaluate once on TEST.

    Args:
        cfg: Config. ``project.seed`` is replaced by ``seed`` for this run.
        condition / real_fraction / seed: The grid cell.
        root: Directory manifest image paths are relative to (repo root by default).
        real: The real manifest (read from ``manifest_path(cfg, "real")`` if omitted).
        plan: A precomputed training-set plan (computed here if omitted).

    Returns:
        One row of ``experiments.csv`` (data_contracts.md §6) plus a few extra columns.
    """
    cfg = run_config(cfg, seed)
    set_seed(seed, cfg["project"]["deterministic"])
    ccfg = cfg["classifier"]
    if ccfg.get("selection_metric", "val_f1") != "val_f1":
        raise ValueError("classifier.selection_metric must be val_f1 (selection on validation only)")
    threshold = float(ccfg.get("decision_threshold", 0.5))

    if real is None:
        real = read_manifest(manifest_path(cfg, "real", root=root))
    if plan is None:
        plan = plan_training_set(cfg, real, condition, real_fraction, seed, root=root)

    train_ds = build_dataset(cfg, plan, root)
    val_ds = build_eval_dataset(cfg, real, "val", root)
    test_ds = build_eval_dataset(cfg, real, "test", root, return_ids=True)
    if len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError("The real manifest has an empty val or test split")

    device = get_device(cfg["project"]["device"])
    tracker = RunTracker(cfg, "classifier", name=f"{condition}_f{real_fraction:g}")
    try:
        tracker.add_info(
            condition=condition, real_fraction=float(real_fraction), classifier_seed=int(seed),
            **plan.summary(),
            n_val=len(val_ds), n_test=len(test_ds),
        )
        if plan.added is not None:
            write_manifest(plan.added, tracker.run_dir / ADDED_IMAGES_FILE, validate=False)

        torch.manual_seed(seed)  # model initialisation depends only on the seed
        model = build_classifier(cfg).to(device)
        weights = class_weights(dataset_labels(train_ds))
        criterion = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
        optimizer = torch.optim.AdamW(model.parameters(), lr=ccfg["lr"], weight_decay=ccfg["weight_decay"])

        train_loader = _loader(train_ds, cfg, shuffle=True, seed=seed)
        val_loader = _loader(val_ds, cfg, shuffle=False, seed=seed)

        best_f1, best_loss, best_epoch, bad_epochs, step = math.nan, math.inf, -1, 0, 0
        patience = int(ccfg["early_stopping_patience"])
        epochs_run = 0
        for epoch in range(1, int(ccfg["epochs"]) + 1):
            model.train()
            total, n, train_true, train_prob = 0.0, 0, [], []
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                step += 1
                total += float(loss.detach()) * len(y)
                n += len(y)
                train_true.append(y.detach().cpu())
                train_prob.append(torch.softmax(logits.detach(), 1)[:, 1].float().cpu())
            train_m = compute_metrics(torch.cat(train_true).numpy(), torch.cat(train_prob).numpy(), threshold)
            tracker.log_metrics({"loss": total / n, "f1": train_m["f1"], "auroc": train_m["auroc"],
                                 "accuracy": train_m["accuracy"]}, step=epoch, split="train")

            val_pred = predict(model, val_loader, device, criterion)
            val_m = compute_metrics(val_pred["y_true"], val_pred["y_prob"], threshold)
            tracker.log_metrics({"loss": val_pred["loss"], "f1": val_m["f1"], "auroc": val_m["auroc"],
                                 "accuracy": val_m["accuracy"]}, step=epoch, split="val")
            epochs_run = epoch

            if math.isnan(best_f1) or val_m["f1"] > best_f1:
                best_f1, best_loss, best_epoch, bad_epochs = val_m["f1"], val_pred["loss"], epoch, 0
                tracker.save_checkpoint(model.state_dict(), epoch=epoch, step=step, name="best",
                                        extra={"val_f1": best_f1, "val_loss": best_loss, "selection": "val_f1"})
            else:
                bad_epochs += 1
            logger.info("[%s f=%g seed=%d] epoch %d train_loss=%.4f val_loss=%.4f val_f1=%.4f (best %.4f @ %d)",
                        condition, real_fraction, seed, epoch, total / n, val_pred["loss"], val_m["f1"],
                        best_f1, best_epoch)
            if bad_epochs >= patience:
                logger.info("Early stopping after epoch %d (no val_f1 improvement for %d epochs)", epoch, patience)
                break

        # ---- the ONLY use of the test set: once, with the checkpoint chosen on validation ----
        ckpt = load_checkpoint(tracker.checkpoint_dir / "best.pt", map_location=device)
        model.load_state_dict(ckpt["model_state"])
        test_pred = predict(model, _loader(test_ds, cfg, shuffle=False, seed=seed), device)
        test_m = compute_metrics(test_pred["y_true"], test_pred["y_prob"], threshold)
        tracker.log_metrics({k: test_m[k] for k in ("accuracy", "precision", "recall", "f1", "auroc")},
                            step=best_epoch, split="test")
        test_preds = predictions_frame(test_pred, threshold)
        test_preds.to_csv(tracker.run_dir / TEST_PREDICTIONS_FILE, index=False)
        # slice-position shortcut check (dataset report §5): AUROC on mid-stack slices only
        band_auc, n_band = math.nan, 0
        if has_slice_positions(real):
            band_auc, n_band = band_auroc(test_preds, relative_position(real), *band(cfg))
            tracker.log_metrics({"band_auroc": band_auc}, step=best_epoch, split="test")

        row = {
            "condition": condition,
            "real_fraction": float(real_fraction),
            "seed": int(seed),
            **plan.summary(),
            "best_epoch": best_epoch,
            "epochs_trained": epochs_run,
            "val_f1": best_f1,
            "val_loss": best_loss,
            **{f"test_{k}": test_m[k] for k in ("accuracy", "precision", "recall", "f1", "auroc")},
            "test_band_auroc": band_auc,
            "n_test_band": n_band,
            "classifier_run_id": tracker.run_id,
        }
        tracker.add_info(result=row)
        return row
    finally:
        tracker.close()
