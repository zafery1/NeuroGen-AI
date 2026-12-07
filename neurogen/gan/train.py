"""Member 2: conditional GAN training on REAL TRAIN images only.

One training run per data fraction (``gan.real_fraction``). The run:

1. selects the real training patients for the fraction (``subsample_train_patients``)
   and records them with ``tracker.save_training_data``, which also refuses anything
   that is not real train data (provenance + leakage guard);
2. trains the generator and discriminator against each other with BCE-with-logits
   and one-sided label smoothing on the real targets; with ``gan.diffaugment`` the
   discriminator sees DiffAugment-ed real and fake images (``neurogen.gan.augment``);
3. logs ``loss_d``, ``loss_g``, ``d_real_mean`` and ``d_fake_mean`` every epoch,
   saves a sample grid from fixed noise and labels every ``sample_every`` epochs (and logs
   its per-label ``diversity_*``, warning when it signals mode collapse) and
   ``checkpoints/last.pt`` every ``checkpoint_every`` epochs.

Checkpoint selection: ``best.pt`` is currently the final epoch. The final criterion
(train/val only, never test) is still to be agreed with Member 4; see docs/member2_gan.md.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from neurogen.common.config import REPO_ROOT, manifest_path
from neurogen.common.dataset import ManifestDataset
from neurogen.common.device import get_device
from neurogen.common.manifest import LABEL_NAMES, read_manifest
from neurogen.common.seed import make_generator, seed_worker
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker
from neurogen.gan.augment import diff_augment
from neurogen.gan.models import NUM_CLASSES, Discriminator, Generator

logger = logging.getLogger(__name__)

GRID_PER_CLASS = 16  # fixed-noise images per label in each sample grid (2 rows of 8)
COLLAPSE_WARNING = 0.03  # sample diversity below this means near-identical images (real LGG slices: ~0.22)


def sample_diversity(images: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Mean pixel standard deviation across the images of each label, e.g. ``{"diversity_tumor": 0.13}``.

    A quick mode-collapse detector: near 0 means every image of that label looks the
    same. Real LGG slices at 64 px give about 0.22.
    """
    return {
        f"diversity_{LABEL_NAMES[int(lab)]}": float(images[labels == lab].std(dim=0).mean())
        for lab in labels.unique()
        if int((labels == lab).sum()) > 1
    }


def run_name(cfg: dict[str, Any]) -> str:
    """Name of a training run, e.g. ``train_f0.25``. The smoke runner looks for it."""
    return f"train_f{cfg['gan']['real_fraction']:g}"


def fixed_noise_and_labels(cfg: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The noise and labels used for every sample grid in a run.

    Drawn from their own seeded generator, so the grid shows the *same* images
    improving from epoch to epoch. Rows are grouped by label: first all
    non-tumor images, then all tumor images.
    """
    gen = make_generator(cfg["project"]["seed"])
    n = GRID_PER_CLASS * NUM_CLASSES
    z = torch.randn(n, cfg["gan"]["latent_dim"], generator=gen)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(GRID_PER_CLASS)
    return z.to(device), labels.to(device)


def _training_loader(cfg: dict[str, Any], root: Path) -> tuple[DataLoader, Any]:
    """Real TRAIN images of the configured fraction, plus the subset manifest."""
    real = read_manifest(manifest_path(cfg, "real", root=root))
    subset = subsample_train_patients(real, cfg["gan"]["real_fraction"], cfg["experiments"]["subset_seed"])
    dataset = ManifestDataset(subset, cfg["project"]["image_size"], root=root, splits=["train"], sources=["real"])
    batch_size = cfg["gan"]["batch_size"]
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        # BatchNorm cannot train on a batch of one, so drop a ragged last batch when there is a full one
        drop_last=len(dataset) > batch_size,
        num_workers=cfg["project"]["num_workers"],
        worker_init_fn=seed_worker,
        generator=make_generator(cfg["project"]["seed"]),
    )
    return loader, subset


def train_gan(cfg: dict[str, Any], root: str | Path | None = None, tracker: RunTracker | None = None) -> str:
    """Train the conditional GAN on the real training patients of ``gan.real_fraction``.

    Args:
        cfg: Loaded config (``project``, ``gan``, ``experiments.subset_seed``, ``paths``).
        root: Directory that manifest ``image_path`` values are relative to
            (default: repo root, as for every real manifest).
        tracker: An already-created ``RunTracker(cfg, "gan", name=run_name(cfg))``. The
            script passes one so it can log to ``<run_dir>/train.log``; created here if None.

    Returns:
        The run_id. The run directory holds ``training_data.csv``, ``metrics.csv``,
        sample grids and ``checkpoints/last.pt`` / ``checkpoints/best.pt``.
    """
    root = Path(root) if root is not None else REPO_ROOT
    gan = cfg["gan"]
    device = get_device(cfg["project"]["device"])
    tracker = tracker if tracker is not None else RunTracker(cfg, "gan", name=run_name(cfg))

    try:
        loader, subset = _training_loader(cfg, root)
        tracker.save_training_data(subset)  # raises unless every row is real train data
        counts = subset["label"].value_counts().to_dict()
        logger.info(
            "Training GAN on %d images from %d patients (fraction %g; %s: %d, %s: %d) on %s",
            len(subset), subset["patient_id"].nunique(), gan["real_fraction"],
            LABEL_NAMES[0], counts.get(0, 0), LABEL_NAMES[1], counts.get(1, 0), device,
        )

        generator, discriminator = Generator(cfg).to(device), Discriminator(cfg).to(device)
        betas = tuple(gan["betas"])
        opt_g = torch.optim.Adam(generator.parameters(), lr=gan["lr_generator"], betas=betas)
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=gan["lr_discriminator"], betas=betas)
        bce = nn.BCEWithLogitsLoss()
        real_target = 1.0 - gan["label_smoothing"]  # one-sided: only real targets are smoothed
        # DiffAugment: D only ever sees augmented images, real and fake alike (see neurogen.gan.augment)
        augment = diff_augment if gan["diffaugment"] else (lambda x: x)
        fixed_z, fixed_labels = fixed_noise_and_labels(cfg, device)
        tracker.add_info(
            device=str(device),
            generator_parameters=sum(p.numel() for p in generator.parameters()),
            discriminator_parameters=sum(p.numel() for p in discriminator.parameters()),
            checkpoint_selection="final epoch (criterion still to be agreed with Member 4)",
            diffaugment=bool(gan["diffaugment"]),
        )

        step = 0
        for epoch in range(1, gan["epochs"] + 1):
            generator.train()
            discriminator.train()
            totals = {"loss_d": 0.0, "loss_g": 0.0, "d_real_mean": 0.0, "d_fake_mean": 0.0}
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                b = images.size(0)
                z = torch.randn(b, gan["latent_dim"], device=device)
                fake = generator(z, labels)  # same label mix as the real batch

                # Discriminator: real -> (smoothed) 1, fake -> 0. detach() keeps G out of this update.
                d_real = discriminator(augment(images), labels)
                d_fake = discriminator(augment(fake.detach()), labels)
                loss_d = bce(d_real, torch.full_like(d_real, real_target)) + bce(d_fake, torch.zeros_like(d_fake))
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()

                # Generator: make D call the fakes real (unsmoothed target).
                d_on_fake = discriminator(augment(fake), labels)
                loss_g = bce(d_on_fake, torch.ones_like(d_on_fake))
                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                opt_g.step()

                if not (math.isfinite(loss_d.item()) and math.isfinite(loss_g.item())):
                    raise FloatingPointError(f"Non-finite GAN loss at epoch {epoch}, step {step}")
                totals["loss_d"] += loss_d.item()
                totals["loss_g"] += loss_g.item()
                totals["d_real_mean"] += torch.sigmoid(d_real).mean().item()
                totals["d_fake_mean"] += torch.sigmoid(d_fake).mean().item()
                step += 1

            metrics = {k: v / len(loader) for k, v in totals.items()}
            tracker.log_metrics(metrics, step=epoch, split="train")
            logger.info(
                "epoch %d/%d  loss_d %.3f  loss_g %.3f  D(real) %.2f  D(fake) %.2f",
                epoch, gan["epochs"], metrics["loss_d"], metrics["loss_g"],
                metrics["d_real_mean"], metrics["d_fake_mean"],
            )

            is_last = epoch == gan["epochs"]
            if epoch % gan["sample_every"] == 0 or is_last:
                generator.eval()
                with torch.no_grad():
                    grid = generator(fixed_z, fixed_labels)
                tracker.save_samples(grid, step=epoch, nrow=8)
                diversity = sample_diversity(grid, fixed_labels)
                tracker.log_metrics(diversity, step=epoch, split="samples")
                logger.info("sample diversity  %s", "  ".join(f"{k} {v:.3f}" for k, v in diversity.items()))
                if min(diversity.values()) < COLLAPSE_WARNING:
                    logger.warning("Sample diversity below %.2f: the generator may be mode-collapsing "
                                   "(real slices are ~0.2); check the sample grid", COLLAPSE_WARNING)
            if epoch % gan["checkpoint_every"] == 0 or is_last:
                state = {"generator": generator.state_dict(), "discriminator": discriminator.state_dict()}
                optim = {"generator": opt_g.state_dict(), "discriminator": opt_d.state_dict()}
                tracker.save_checkpoint(state, epoch=epoch, step=step, optimizer_state=optim, name="last")
                if is_last:
                    tracker.save_checkpoint(state, epoch=epoch, step=step, optimizer_state=optim, name="best",
                                            extra={"selection": "final epoch"})

        logger.info("GAN run %s finished: %s", tracker.run_id, tracker.checkpoint_dir / "best.pt")
        return tracker.run_id
    finally:
        tracker.close()