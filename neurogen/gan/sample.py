"""Member 2: generate synthetic images + the synthetic_gan_f<fraction>.csv manifest.

Shared generator interface (Member 3 implements the same signature):

    generate(model, labels: torch.Tensor, device: torch.device, seed: int) -> torch.Tensor
        returns [B, 1, H, W] float32 in [-1, 1], one image per label.

A sampling run loads a trained generator checkpoint, inherits the training run's
``training_data.csv`` (provenance), writes ``gan.samples_per_class`` PNGs per label to
``data/synthetic/{size}/gan/<sampling_run_id>/<label_name>/`` and writes the manifest to
``manifest_path(cfg, "gan", fraction=gan.real_fraction)``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from neurogen.common.config import REPO_ROOT, manifest_path, resolve_path
from neurogen.common.device import get_device
from neurogen.common.experiment_design import required_samples_per_class
from neurogen.common.image_io import save_tensor_batch
from neurogen.common.manifest import LABEL_NAMES, LABELS, read_manifest, write_manifest
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker, load_checkpoint
from neurogen.gan.models import Generator

logger = logging.getLogger(__name__)

SAMPLE_BATCH_SIZE = 256  # images generated per forward pass (memory only; does not change the images' meaning)
EXPECTED_PASS_RATE = 0.5  # until Member 4 measures the real QA pass rate (docs/member2_gan.md)


def generate(model: torch.nn.Module, labels: torch.Tensor, device: torch.device, seed: int) -> torch.Tensor:
    """One image per label: ``[len(labels), 1, H, W]``, float32, in [-1, 1], on the CPU.

    The noise is drawn on the CPU from a generator seeded with ``seed`` and then moved
    to ``device``, so the same model, labels and seed give the same images.
    The model is put in eval mode (BatchNorm uses its running statistics).
    """
    model.eval()
    noise_gen = torch.Generator().manual_seed(seed)
    z = torch.randn(len(labels), model.latent_dim, generator=noise_gen)
    with torch.no_grad():
        images = model(z.to(device), labels.to(device))
    return images.float().cpu().clamp(-1.0, 1.0)


def load_generator(checkpoint_path: str | Path, device: torch.device) -> tuple[Generator, dict[str, Any]]:
    """Rebuild the generator from a training checkpoint (using the config it was trained with)."""
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    generator = Generator(ckpt["config"])
    generator.load_state_dict(ckpt["model_state"]["generator"])
    return generator.to(device).eval(), ckpt


def _check_checkpoint_matches(cfg: dict[str, Any], ckpt: dict[str, Any], checkpoint_path: str | Path) -> None:
    """Refuse a checkpoint trained at another fraction or image size than the sampling config."""
    trained = ckpt["config"]
    for section, key in (("gan", "real_fraction"), ("project", "image_size")):
        if trained[section][key] != cfg[section][key]:
            raise ValueError(
                f"{checkpoint_path} was trained with {section}.{key}={trained[section][key]}, but sampling uses "
                f"{cfg[section][key]}. Pass --set {section}.{key}={trained[section][key]} or another checkpoint."
            )


def _warn_if_too_few(cfg: dict[str, Any], root: Path) -> None:
    """Warn if samples_per_class is below what M5 needs for the filtered condition."""
    path = manifest_path(cfg, "real", root=root)
    if not path.is_file():
        return
    full_subset = subsample_train_patients(read_manifest(path), 1.0, cfg["experiments"]["subset_seed"])
    needed = required_samples_per_class(full_subset, cfg["experiments"]["synthetic_to_real_ratio"], EXPECTED_PASS_RATE)
    have = cfg["gan"]["samples_per_class"]
    if have < needed:
        logger.warning(
            "gan.samples_per_class=%d is below required_samples_per_class=%d (100%% subset, pass rate %.2f). "
            "M5's filtered condition may raise InsufficientImagesError; use --set gan.samples_per_class=%d.",
            have, needed, EXPECTED_PASS_RATE, needed,
        )


def sample_to_manifest(
    cfg: dict[str, Any],
    checkpoint_path: str | Path,
    root: str | Path | None = None,
    tracker: RunTracker | None = None,
) -> str:
    """Write ``samples_per_class`` images per label + the manifest; return the sampling run_id.

    Args:
        cfg: Loaded config. ``gan.real_fraction`` and ``project.image_size`` must match the
            checkpoint; ``gan.samples_per_class`` and ``project.seed`` control what is written.
        checkpoint_path: ``<runs>/gan/<train_run_id>/checkpoints/<name>.pt`` from ``train_gan``.
        root: Directory that manifest ``image_path`` values are relative to (default: repo root).
        tracker: An already-created ``RunTracker(cfg, "gan", name="sample")``; created if None.

    The same checkpoint, config and seed give byte-identical images. Batch ``i`` (counting
    over both labels) uses noise seed ``project.seed + i``.
    """
    root = Path(root) if root is not None else REPO_ROOT
    gan = cfg["gan"]
    fraction = gan["real_fraction"]
    device = get_device(cfg["project"]["device"])
    tracker = tracker if tracker is not None else RunTracker(cfg, "gan", name="sample")

    try:
        generator, ckpt = load_generator(checkpoint_path, device)
        _check_checkpoint_matches(cfg, ckpt, checkpoint_path)
        tracker.inherit_training_data(checkpoint_path)  # provenance: which real patients the generator saw
        _warn_if_too_few(cfg, root)

        out_dir = resolve_path(cfg, "synthetic_dir", root) / "gan" / tracker.run_id
        n_per_class = gan["samples_per_class"]
        seed = cfg["project"]["seed"]
        rows: list[dict[str, Any]] = []
        batch_index = 0
        for label in LABELS:
            label_dir = out_dir / LABEL_NAMES[label]
            for start in range(0, n_per_class, SAMPLE_BATCH_SIZE):
                n = min(SAMPLE_BATCH_SIZE, n_per_class - start)
                images = generate(generator, torch.full((n,), label, dtype=torch.long), device, seed + batch_index)
                batch_index += 1
                ids = [f"{tracker.run_id}_{len(rows) + i:06d}" for i in range(n)]
                paths = [label_dir / f"{image_id}.png" for image_id in ids]
                save_tensor_batch(images, paths)
                if start == 0:  # a preview grid per label in the run folder and TensorBoard
                    tracker.save_samples(images[:32], step=0, nrow=8, tag=f"preview_{LABEL_NAMES[label]}")
                rows += [
                    {
                        "image_id": image_id,
                        "image_path": path.relative_to(root).as_posix(),
                        "label": label,
                        "source": "gan",
                        "split": "train",
                        "patient_id": "",
                        "generation_run_id": tracker.run_id,
                        "quality_status": "pending",
                    }
                    for image_id, path in zip(ids, paths)
                ]
            logger.info("Wrote %d %s images to %s", n_per_class, LABEL_NAMES[label], label_dir)

        manifest = manifest_path(cfg, "gan", fraction=fraction, root=root)
        write_manifest(pd.DataFrame(rows), manifest)
        tracker.add_info(
            samples_per_class=n_per_class,
            real_fraction=fraction,
            checkpoint_epoch=ckpt["epoch"],
            train_run_id=ckpt["run_id"],
            manifest=str(manifest),
        )
        logger.info("Wrote %d rows to %s (generation_run_id %s)", len(rows), manifest, tracker.run_id)
        return tracker.run_id
    finally:
        tracker.close()
