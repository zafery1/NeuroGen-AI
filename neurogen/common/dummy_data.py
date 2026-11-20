"""Tiny synthetic stand-in dataset for development and tests.

The images are NOT realistic MRI: a noisy ellipse ("head") plus, for label 1,
a bright blob ("tumor"). They let every member build and test their pipeline
against the real manifest format before the real dataset is prepared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurogen.common.config import REPO_ROOT, manifest_path, resolve_path
from neurogen.common.image_io import save_grayscale
from neurogen.common.manifest import MANIFEST_COLUMNS, write_manifest
from neurogen.common.splits import patient_level_split


def _make_image(rng: np.random.Generator, size: int, tumor: bool) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    head = (((xx - 0.5) / 0.38) ** 2 + ((yy - 0.5) / 0.45) ** 2) <= 1.0
    img = np.where(head, 0.45, 0.0) + rng.normal(0, 0.05, (size, size))
    if tumor:
        cx, cy = rng.uniform(0.35, 0.65, size=2)
        r = rng.uniform(0.06, 0.12)
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2
        img = np.where(blob & head, 0.9, img)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def make_dummy_dataset(
    out_dir: str | Path,
    image_size: int = 64,
    n_patients: int = 20,
    images_per_patient: int = 3,
    seed: int = 0,
    ratios: dict[str, float] | None = None,
    manifest_name: str = "real.csv",
    with_patient_ids: bool = True,
) -> pd.DataFrame:
    """Write dummy grayscale PNGs and a valid, split ``real`` manifest.

    Image paths in the manifest are relative to ``out_dir``, so pass
    ``root=out_dir`` to :class:`~neurogen.common.dataset.ManifestDataset`.
    Half of the patients are tumor patients (label 1).

    Returns:
        The manifest DataFrame (also written to ``out_dir / manifest_name``).
    """
    out_dir = Path(out_dir)
    ratios = ratios or {"train": 0.7, "val": 0.15, "test": 0.15}
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        label = p % 2
        for i in range(images_per_patient):
            image_id = f"real_{p:04d}_{i:02d}"
            rel_path = Path("images") / f"{image_id}.png"
            save_grayscale(_make_image(rng, image_size, tumor=bool(label)), out_dir / rel_path)
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": rel_path.as_posix(),
                    "label": label,
                    "source": "real",
                    "split": "",
                    "patient_id": f"patient_{p:04d}" if with_patient_ids else f"img_{image_id}",
                    "generation_run_id": "",
                    "quality_status": "not_applicable",
                }
            )
    df = patient_level_split(pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)), ratios, seed)
    write_manifest(df, out_dir / manifest_name)
    return df


def make_smoke_dataset(
    cfg: dict[str, Any],
    root: str | Path | None = None,
    n_patients: int = 40,
    images_per_patient: int = 5,
) -> pd.DataFrame:
    """Write dummy images + ``real.csv`` exactly where the pipeline expects real data.

    Only allowed under the ``smoke`` profile, so dummy images can never be mixed
    into the real ``data/processed`` / ``data/manifests`` folders. Image paths are
    stored relative to ``root`` (default: repo root), like real manifests.
    """
    if cfg.get("active_profile") != "smoke":
        raise ValueError("Dummy data may only be written with the smoke profile (--profile smoke)")
    root = Path(root) if root is not None else REPO_ROOT
    image_dir = resolve_path(cfg, "processed_dir", root)
    df = make_dummy_dataset(
        image_dir,
        image_size=cfg["project"]["image_size"],
        n_patients=n_patients,
        images_per_patient=images_per_patient,
        seed=cfg["project"]["seed"],
        ratios=cfg["data"]["split_ratios"],
    )
    (image_dir / "real.csv").unlink()  # the canonical manifest lives in manifest_dir
    rel_dir = image_dir.relative_to(root)
    df["image_path"] = [(rel_dir / p).as_posix() for p in df["image_path"]]
    write_manifest(df, manifest_path(cfg, "real", root=root))
    return df
