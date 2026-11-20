"""Standard run directory, TensorBoard logging and checkpoint format.

Every training or sampling run creates exactly one directory::

    outputs/runs/<component>/<run_id>/
    ├── config.yaml        # full resolved config used for the run
    ├── run_info.json      # run_id, component, seed, device, versions, start/end time, notes
    ├── metrics.csv        # long format: step,split,name,value,wall_time
    ├── training_data.csv  # generative/QA runs: exact real-train manifest used (provenance)
    ├── train.log          # log file (when passed to get_logger by the script)
    ├── tensorboard/       # TensorBoard event files
    ├── samples/           # image grids, step_0000100.png
    └── checkpoints/       # last.pt, best.pt, epoch_0010.pt

``run_id`` = ``<component>_<YYYYmmdd-HHMMSS>_seed<seed>[_<name>]``. For
synthetic images, the sampling run's ``run_id`` is what goes into the
manifest's ``generation_run_id`` column; its ``config.yaml`` / ``run_info.json``
record which checkpoint produced the images.

Checkpoint dict (``torch.save``)::

    {"model_state": ..., "optimizer_state": ... | None, "epoch": int, "step": int,
     "run_id": str, "config": dict, "extra": dict}

Models with several networks (GAN generator + discriminator, diffusion EMA)
store them as ``model_state = {"generator": ..., "discriminator": ...}`` and
``optimizer_state = {"generator": ..., "discriminator": ...}``.

View all runs with:  ``tensorboard --logdir outputs/runs``
"""

from __future__ import annotations

import csv
import json
import logging
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torchvision.utils import save_image

from neurogen.common.config import resolve_path
from neurogen.common.manifest import assert_generative_training_set, write_manifest
from neurogen.common.provenance import TRAINING_DATA_FILE, ProvenanceError

logger = logging.getLogger(__name__)

COMPONENTS = ("data", "gan", "diffusion", "quality", "classifier")


class RunTracker:
    """Creates the run directory and records config, metrics, samples and checkpoints.

    Example::

        tracker = RunTracker(cfg, "gan")
        for epoch in range(...):
            tracker.log_metrics({"loss_g": lg, "loss_d": ld}, step=epoch, split="train")
            tracker.save_samples(fake_images, step=epoch)
            tracker.save_checkpoint({"generator": G.state_dict(), "discriminator": D.state_dict()},
                                    epoch=epoch, step=global_step, name="last")
        tracker.close()
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        component: str,
        name: str | None = None,
        runs_dir: str | Path | None = None,
        use_tensorboard: bool = True,
    ) -> None:
        if component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
        self.cfg = cfg
        self.component = component
        seed = cfg["project"]["seed"]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{component}_{stamp}_seed{seed}" + (f"_{name}" if name else "")

        base = Path(runs_dir) if runs_dir is not None else resolve_path(cfg, "runs_dir")
        self.run_dir = base / component / self.run_id
        suffix = 1
        while self.run_dir.exists():  # two runs started within the same second
            self.run_dir = base / component / f"{self.run_id}-{suffix}"
            suffix += 1
        self.run_id = self.run_dir.name

        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.sample_dir = self.run_dir / "samples"
        for d in (self.checkpoint_dir, self.sample_dir):
            d.mkdir(parents=True, exist_ok=True)

        with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

        self.info: dict[str, Any] = {
            "run_id": self.run_id,
            "component": component,
            "seed": seed,
            "image_size": cfg["project"]["image_size"],
            "start_time": datetime.now().isoformat(timespec="seconds"),
            "end_time": None,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "notes": {},
        }
        self._write_info()

        self.metrics_path = self.run_dir / "metrics.csv"
        with open(self.metrics_path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(["step", "split", "name", "value", "wall_time"])

        self.writer = None
        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
        logger.info("Run %s -> %s", self.run_id, self.run_dir)

    def _write_info(self) -> None:
        with open(self.run_dir / "run_info.json", "w", encoding="utf-8") as fh:
            json.dump(self.info, fh, indent=2)

    def add_info(self, **notes: Any) -> None:
        """Record extra JSON-serialisable facts (device, checkpoint used, dataset sizes...)."""
        self.info["notes"].update(notes)
        self._write_info()

    def save_training_data(self, df: pd.DataFrame) -> Path:
        """Record the exact real-train manifest a generative/QA model is trained on.

        Required for every GAN, diffusion and autoencoder training run: it is what
        :func:`neurogen.common.provenance.assert_synthetic_within_patients` checks.
        """
        assert_generative_training_set(df)
        path = write_manifest(df, self.run_dir / TRAINING_DATA_FILE)
        self.add_info(n_training_images=len(df), n_training_patients=int(df["patient_id"].nunique()))
        return path

    def inherit_training_data(self, checkpoint_path: str | Path) -> Path:
        """Sampling runs: copy ``training_data.csv`` from the run that produced ``checkpoint_path``.

        Expects the standard layout ``<runs>/<component>/<run_id>/checkpoints/<name>.pt``.
        """
        source_run_dir = Path(checkpoint_path).resolve().parent.parent
        source = source_run_dir / TRAINING_DATA_FILE
        if not source.is_file():
            raise ProvenanceError(f"{source} not found; the training run did not call save_training_data")
        dest = self.run_dir / TRAINING_DATA_FILE
        shutil.copyfile(source, dest)
        self.add_info(checkpoint=str(checkpoint_path), source_run_id=source_run_dir.name)
        return dest

    def log_metrics(self, metrics: dict[str, float], step: int, split: str = "train") -> None:
        """Append scalars to ``metrics.csv`` and TensorBoard (tag ``<split>/<name>``)."""
        now = time.time()
        with open(self.metrics_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for name, value in metrics.items():
                value = float(value)
                w.writerow([step, split, name, value, f"{now:.3f}"])
                if self.writer is not None:
                    self.writer.add_scalar(f"{split}/{name}", value, step)

    def save_samples(self, images: torch.Tensor, step: int, nrow: int = 8, tag: str = "samples") -> Path:
        """Save a ``[B, 1, H, W]`` batch in ``[-1, 1]`` as a PNG grid and to TensorBoard."""
        path = self.sample_dir / f"{tag}_step_{step:07d}.png"
        grid_images = (images.detach().float().cpu().clamp(-1, 1) + 1) / 2
        save_image(grid_images, path, nrow=nrow)
        if self.writer is not None:
            self.writer.add_images(tag, grid_images, step)
        return path

    def save_checkpoint(
        self,
        model_state: dict[str, Any],
        epoch: int,
        step: int,
        optimizer_state: dict[str, Any] | None = None,
        name: str = "last",
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Save a checkpoint in the standard format to ``checkpoints/<name>.pt``."""
        path = self.checkpoint_dir / f"{name}.pt"
        torch.save(
            {
                "model_state": model_state,
                "optimizer_state": optimizer_state,
                "epoch": epoch,
                "step": step,
                "run_id": self.run_id,
                "config": self.cfg,
                "extra": extra or {},
            },
            path,
        )
        return path

    def close(self) -> None:
        self.info["end_time"] = datetime.now().isoformat(timespec="seconds")
        self._write_info()
        if self.writer is not None:
            self.writer.close()


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint saved by :meth:`RunTracker.save_checkpoint`.

    Uses ``weights_only=True`` so loading never executes arbitrary pickled code.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    missing = {"model_state", "epoch", "step", "run_id", "config"} - set(ckpt)
    if missing:
        raise ValueError(f"{path} is not a standard NeuroGen checkpoint; missing {sorted(missing)}")
    return ckpt
