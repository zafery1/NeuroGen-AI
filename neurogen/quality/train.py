"""Member 4: train the quality autoencoder on the permitted real training fraction.

One run per data fraction (``quality.real_fraction``), on the SAME patient subset as the
generator it will score (``subsample_train_patients`` with ``experiments.subset_seed``), so
patients unavailable at that fraction never influence which synthetic images pass.

Every epoch logs ``recon_mse`` on real train and on real val. ``best.pt`` is the epoch
with the lowest val error (model selection on val, never test); ``last.pt`` is the final epoch.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from neurogen.common.config import REPO_ROOT, manifest_path
from neurogen.common.dataset import ManifestDataset
from neurogen.common.device import get_device
from neurogen.common.manifest import read_manifest
from neurogen.common.seed import make_generator, seed_worker
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker
from neurogen.quality.autoencoder import ConvAutoencoder
from neurogen.quality.metrics import per_image_mse

logger = logging.getLogger(__name__)

GRID_IMAGES = 16  # val images shown (originals above reconstructions) in the sample grid


def run_name(cfg: dict[str, Any]) -> str:
    """Name of a training run, e.g. ``train_f0.25``. Member 5 and the filter look for it."""
    return f"train_f{cfg['quality']['real_fraction']:g}"


def _loader(cfg: dict[str, Any], df, root: Path, shuffle: bool) -> DataLoader:
    dataset = ManifestDataset(df, cfg["project"]["image_size"], root=root)
    batch_size = cfg["quality"]["batch_size"]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle and len(dataset) > batch_size,  # BatchNorm cannot train on a batch of one
        num_workers=cfg["project"]["num_workers"],
        worker_init_fn=seed_worker,
        generator=make_generator(cfg["project"]["seed"]),
    )


def evaluate_recon_mse(model: ConvAutoencoder, loader: DataLoader, device: torch.device) -> float:
    """Mean per-image reconstruction MSE over a loader, in eval mode."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            total += per_image_mse(images, model(images)).sum().item()
            count += images.size(0)
    return total / max(count, 1)


def train_autoencoder(cfg: dict[str, Any], root: str | Path | None = None, tracker: RunTracker | None = None) -> str:
    """Train the autoencoder on the real train patients of ``quality.real_fraction``; return the run_id.

    Args:
        cfg: Loaded config (``project``, ``quality``, ``experiments.subset_seed``, ``paths``).
        root: Directory that manifest ``image_path`` values are relative to (default: repo root).
        tracker: An already-created ``RunTracker(cfg, "quality", name=run_name(cfg))``; the
            script passes one so it can log to ``<run_dir>/train.log``. Created here if None.
    """
    root = Path(root) if root is not None else REPO_ROOT
    q = cfg["quality"]
    device = get_device(cfg["project"]["device"])
    tracker = tracker if tracker is not None else RunTracker(cfg, "quality", name=run_name(cfg))

    try:
        real = read_manifest(manifest_path(cfg, "real", root=root))
        subset = subsample_train_patients(real, q["real_fraction"], cfg["experiments"]["subset_seed"])
        tracker.save_training_data(subset)  # raises unless every row is real train data
        val = real[(real["source"] == "real") & (real["split"] == "val")].sort_values("image_id")
        train_loader = _loader(cfg, subset, root, shuffle=True)
        val_loader = _loader(cfg, val, root, shuffle=False)
        logger.info("Training autoencoder on %d images from %d patients (fraction %g), validating on %d val images, on %s",
                    len(subset), subset["patient_id"].nunique(), q["real_fraction"], len(val), device)

        model = ConvAutoencoder(cfg).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=q["lr"])
        tracker.add_info(device=str(device), parameters=sum(p.numel() for p in model.parameters()),
                         n_val_images=len(val), checkpoint_selection="lowest real val recon_mse")
        grid_images = torch.stack([val_loader.dataset[i][0] for i in range(min(GRID_IMAGES, len(val)))]).to(device)

        best_val, best_epoch, step = float("inf"), 0, 0
        for epoch in range(1, q["epochs"] + 1):
            model.train()
            total, count = 0.0, 0
            for images, _ in train_loader:
                images = images.to(device)
                loss = per_image_mse(images, model(images)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item() * images.size(0)
                count += images.size(0)
                step += 1
            train_mse = total / count
            val_mse = evaluate_recon_mse(model, val_loader, device)
            tracker.log_metrics({"recon_mse": train_mse}, step=epoch, split="train")
            tracker.log_metrics({"recon_mse": val_mse}, step=epoch, split="val")

            state = model.state_dict()
            improved = val_mse < best_val
            if improved:
                best_val, best_epoch = val_mse, epoch
                tracker.save_checkpoint(state, epoch=epoch, step=step, optimizer_state=optimizer.state_dict(),
                                        name="best", extra={"val_recon_mse": val_mse})
                with torch.no_grad():
                    tracker.save_samples(torch.cat([grid_images, model(grid_images)]), step=epoch, nrow=GRID_IMAGES // 2,
                                         tag="val_reconstructions")
            logger.info("epoch %d/%d  train recon_mse %.4f  val recon_mse %.4f%s",
                        epoch, q["epochs"], train_mse, val_mse, "  (best)" if improved else "")

        tracker.save_checkpoint(model.state_dict(), epoch=q["epochs"], step=step,
                                optimizer_state=optimizer.state_dict(), name="last")
        tracker.add_info(best_epoch=best_epoch, best_val_recon_mse=best_val)
        logger.info("Autoencoder run %s finished: best epoch %d (val recon_mse %.4f)", tracker.run_id, best_epoch, best_val)
        return tracker.run_id
    finally:
        tracker.close()
