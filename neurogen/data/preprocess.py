"""Member 1: raw LGG dataset -> processed PNGs + split real manifest.

Dataset: LGG MRI Segmentation (Buda et al., Kaggle ``mateuszbuda/lgg-mri-segmentation``),
110 TCGA lower-grade glioma patients. Expected layout under ``paths.raw_dir``::

    kaggle_3m/<patient>/<patient>_<slice>.tif        3 channels: pre-contrast, FLAIR, post-contrast
    kaggle_3m/<patient>/<patient>_<slice>_mask.tif   manual tumor mask for that slice

The Kaggle download also contains a second, nested copy of the same folder
(``lgg-mri-segmentation/kaggle_3m``). Only the top-level ``kaggle_3m`` is used.

See docs/member1_data.md for the full specification.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from neurogen.common.config import REPO_ROOT, manifest_path, resolve_path
from neurogen.common.image_io import load_grayscale, save_grayscale
from neurogen.common.manifest import LABEL_NAMES, write_manifest
from neurogen.common.splits import patient_level_split, split_summary

logger = logging.getLogger(__name__)

LGG_SUBDIR = "kaggle_3m"
FLAIR_CHANNEL = 1  # channel order in the LGG .tif files: 0 pre-contrast, 1 FLAIR, 2 post-contrast
_SLICE_RE = re.compile(r"^(?P<patient>.+)_(?P<slice>\d+)\.tif$")


def _mask_has_tumor(mask_path: Path) -> bool:
    """True if any pixel of the mask is non-zero."""
    with Image.open(mask_path) as mask:
        return bool(np.asarray(mask.convert("L")).max() > 0)


def build_raw_index(cfg: dict[str, Any], root: str | Path | None = None) -> pd.DataFrame:
    """Scan ``paths.raw_dir`` and return one row per LGG slice.

    ``root`` anchors a relative ``paths.raw_dir`` (default: repo root).

    Columns:
        raw_path, mask_path: paths relative to ``paths.raw_dir`` (POSIX style).
        patient_id: the patient folder name, e.g. ``TCGA_CS_4941_19960909``.
        slice_num: the slice number from the file name (1-based position in the stack).
        label: 1 if the mask has any tumor pixel, else 0.

    Rows are sorted by ``patient_id`` then ``slice_num``, so the result does not
    depend on file-system order.
    """
    raw_dir = resolve_path(cfg, "raw_dir", root if root is not None else REPO_ROOT)
    lgg_dir = raw_dir / LGG_SUBDIR
    if not lgg_dir.is_dir():
        raise FileNotFoundError(
            f"Expected the LGG folder at {lgg_dir}. Download mateuszbuda/lgg-mri-segmentation "
            f"and copy its top-level '{LGG_SUBDIR}' folder into paths.raw_dir."
        )

    rows = []
    for image_path in sorted(lgg_dir.glob("*/*.tif")):
        if image_path.stem.endswith("_mask"):
            continue
        match = _SLICE_RE.match(image_path.name)
        if match is None or match["patient"] != image_path.parent.name:
            raise ValueError(f"Unexpected file name {image_path.name!r} in folder {image_path.parent.name!r}")
        mask_path = image_path.with_name(f"{image_path.stem}_mask.tif")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask for {image_path}")
        rows.append(
            {
                "raw_path": image_path.relative_to(raw_dir).as_posix(),
                "mask_path": mask_path.relative_to(raw_dir).as_posix(),
                "patient_id": image_path.parent.name,
                "slice_num": int(match["slice"]),
                "label": int(_mask_has_tumor(mask_path)),
            }
        )
    if not rows:
        raise FileNotFoundError(f"No LGG slices found under {lgg_dir}")

    index = pd.DataFrame(rows).sort_values(["patient_id", "slice_num"]).reset_index(drop=True)

    per_patient = index.groupby("patient_id")["slice_num"]
    gaps = per_patient.apply(lambda s: list(s) != list(range(1, len(s) + 1)))
    if gaps.any():
        logger.warning("%d patient(s) have non-contiguous slice numbers, e.g. %s",
                       int(gaps.sum()), list(gaps[gaps].index[:3]))
    counts = index["label"].value_counts().to_dict()
    sizes = per_patient.size()
    logger.info(
        "Raw index: %d slices from %d patients (label 0: %d, label 1: %d); slices per patient min %d / median %d / max %d",
        len(index), index["patient_id"].nunique(), counts.get(0, 0), counts.get(1, 0),
        sizes.min(), int(sizes.median()), sizes.max(),
    )
    return index


def load_flair(path: str | Path) -> np.ndarray:
    """Return the FLAIR channel of one LGG slice as ``uint8 [H, W]``.

    Takes channel ``FLAIR_CHANNEL`` directly. ``convert("L")`` (as in
    ``image_io.load_grayscale``) would blend the three MRI sequences into one.
    """
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb[..., FLAIR_CHANNEL])


def patient_intensity_scale(paths: list[str | Path], cfg: dict[str, Any]) -> float:
    """FLAIR value that maps to 255 for one patient.

    The ``data.patient_percentile`` percentile of all FLAIR brain pixels
    (``> data.brain_threshold``) across every slice of the patient. Tumor pixels
    are included and masks are not used, so labels never influence the scaling.
    One value per patient means every slice of that patient is scaled the same way.
    """
    threshold = cfg["data"]["brain_threshold"]
    brain = [flair[flair > threshold] for flair in (load_flair(p) for p in paths)]
    values = np.concatenate(brain) if brain else np.empty(0)
    if values.size == 0:
        raise ValueError(f"No FLAIR pixels above brain_threshold={threshold} in {len(paths)} slice(s)")
    return float(np.percentile(values, cfg["data"]["patient_percentile"]))


def preprocess_image(
    path: str | Path,
    image_size: int,
    cfg: dict[str, Any],
    scale_max: float | None = None,
) -> np.ndarray:
    """Load one LGG slice and return its processed FLAIR as ``uint8 [image_size, image_size]``.

    Steps: FLAIR channel -> intensity scaling -> resize (LANCZOS) -> uint8.

    Intensity (``data.intensity_normalization``):
        patient_percentile: ``value * 255 / scale_max``, clipped to [0, 255]. ``scale_max``
            comes from :func:`patient_intensity_scale` for this slice's patient.
            Background stays 0. Evens out brightness differences between patients
            and scanners while keeping slices of one patient comparable.
        none: keep the dataset's 8-bit values.

    No brain crop: LGG slices are already centred and the same size, and a
    per-slice crop would zoom each slice by a different amount.
    """
    flair = load_flair(path).astype(np.float32)

    mode = cfg["data"]["intensity_normalization"]
    if mode == "patient_percentile":
        if scale_max is None or scale_max <= 0:
            raise ValueError("intensity_normalization=patient_percentile needs a positive scale_max")
        flair = np.clip(flair * (255.0 / scale_max), 0.0, 255.0)
    elif mode != "none":
        raise ValueError(f"Unsupported data.intensity_normalization {mode!r}; use patient_percentile or none")

    if flair.shape != (image_size, image_size):
        resized = Image.fromarray(flair).resize((image_size, image_size), Image.LANCZOS)
        flair = np.asarray(resized, dtype=np.float32)
    # LANCZOS can overshoot slightly past 0 and 255 near sharp edges
    return np.clip(np.round(flair), 0, 255).astype(np.uint8)


def _flair_hash(path: str | Path) -> str:
    """SHA-256 of a slice's raw FLAIR pixels (before any scaling or resizing)."""
    flair = load_flair(path)
    h = hashlib.sha256(str(flair.shape).encode())
    h.update(flair.tobytes())
    return h.hexdigest()


def find_cross_split_near_duplicates(df: pd.DataFrame, root: str | Path, threshold: float) -> pd.DataFrame:
    """Val/test images whose pixel correlation with some train image is ``>= threshold``.

    Every val/test image is compared with every train image (Pearson correlation of
    the full processed pixels, one matrix product). A coarse perceptual hash does not
    work here: at 8x8 every brain slice is "a bright oval in a dark frame", so it
    matches slices of different patients. Correlation is least sensitive on top-of-head
    slices (small smooth brain, mostly background), which is why the threshold is high.

    Returns:
        One row per flagged val/test image: ``image_id``, ``patient_id``, ``split``,
        ``train_image_id``, ``train_patient_id``, ``corr`` (empty if none).
    """
    columns = ["image_id", "patient_id", "split", "train_image_id", "train_patient_id", "corr"]
    is_train = (df["split"] == "train").to_numpy()
    if is_train.all() or not is_train.any():
        return pd.DataFrame(columns=columns)

    pixels = np.stack([load_grayscale(Path(root) / p).astype(np.float32).ravel() for p in df["image_path"]])
    pixels -= pixels.mean(axis=1, keepdims=True)
    pixels /= np.linalg.norm(pixels, axis=1, keepdims=True) + 1e-8  # blank images get ~0 correlation
    corr = pixels[~is_train] @ pixels[is_train].T                    # [n_eval, n_train]

    best = corr.argmax(axis=1)
    best_corr = corr[np.arange(len(best)), best]
    flagged = np.flatnonzero(best_corr >= threshold)
    evals, trains = df[~is_train].reset_index(drop=True), df[is_train].reset_index(drop=True)
    return pd.DataFrame(
        {
            "image_id": evals["image_id"].iloc[flagged].to_numpy(),
            "patient_id": evals["patient_id"].iloc[flagged].to_numpy(),
            "split": evals["split"].iloc[flagged].to_numpy(),
            "train_image_id": trains["image_id"].iloc[best[flagged]].to_numpy(),
            "train_patient_id": trains["patient_id"].iloc[best[flagged]].to_numpy(),
            "corr": best_corr[flagged].round(4),
        },
        columns=columns,
    )


def run_preprocessing(cfg: dict[str, Any], root: str | Path | None = None) -> pd.DataFrame:
    """Full pipeline: raw index -> drop empty slices -> dedupe -> per-patient scale -> split -> PNGs
    -> near-duplicate check -> ``real.csv``.

    Args:
        cfg: Loaded config. Uses ``project.image_size``, ``project.seed``, the
            ``data`` section and ``paths.raw_dir`` / ``processed_dir`` / ``manifest_dir``.
        root: Directory that manifest ``image_path`` values are relative to
            (default: repo root, as for every real manifest).

    Returns:
        The real manifest that was written, with the extra column ``slice_num``
        (position in the patient's stack, needed for slice-position checks).

    Empty slices (``data.drop_empty_slices``) contain no brain, so the tumor
    question does not apply to them; they would be free "non-tumor" answers.

    Exact duplicates are found on the raw FLAIR before resizing, so the 64 and
    128 px manifests drop the same slices. The split depends only on patient ids,
    patient labels, ratios and seed, so both sizes get identical split assignments.
    """
    root = Path(root) if root is not None else REPO_ROOT
    size = cfg["project"]["image_size"]
    raw_dir = resolve_path(cfg, "raw_dir", root)
    image_dir = resolve_path(cfg, "processed_dir", root)

    index = build_raw_index(cfg, root)
    raw_paths = [raw_dir / p for p in index["raw_path"]]

    # 0. slices with no brain (only faint background noise)
    if cfg["data"]["drop_empty_slices"]:
        threshold = cfg["data"]["brain_threshold"]
        empty = pd.Series([not (load_flair(p) > threshold).any() for p in raw_paths], index=index.index)
        if empty.any():
            logger.warning(
                "Dropping %d empty slice(s) (no FLAIR pixel above brain_threshold=%d) from %d patient(s), "
                "label counts %s",
                int(empty.sum()), threshold, index.loc[empty, "patient_id"].nunique(),
                index.loc[empty, "label"].value_counts().to_dict(),
            )
        index = index[~empty].reset_index(drop=True)
        raw_paths = [raw_dir / p for p in index["raw_path"]]

    # 1. exact duplicates (keep the first occurrence in patient/slice order)
    hashes = pd.Series([_flair_hash(p) for p in raw_paths], index=index.index)
    duplicate = hashes.duplicated(keep="first")
    if duplicate.any():
        dup_rows = index[duplicate]
        logger.warning(
            "Removing %d exact-duplicate slice(s) (FLAIR pixels identical to an earlier slice), "
            "from %d patient(s), label counts %s",
            int(duplicate.sum()), dup_rows["patient_id"].nunique(), dup_rows["label"].value_counts().to_dict(),
        )
    index = index[~duplicate].reset_index(drop=True)
    raw_paths = [raw_dir / p for p in index["raw_path"]]

    # 2. one intensity scale per patient (masks are not used)
    mode = cfg["data"]["intensity_normalization"]
    scales: dict[str, float | None] = {}
    for pid, rows in index.groupby("patient_id").groups.items():
        scales[pid] = (
            patient_intensity_scale([raw_paths[i] for i in rows], cfg) if mode == "patient_percentile" else None
        )
    if mode == "patient_percentile":
        values = pd.Series(scales)
        logger.info("Patient intensity scale (p%s): min %.0f / median %.0f / max %.0f",
                    cfg["data"]["patient_percentile"], values.min(), values.median(), values.max())

    # 3. manifest rows (ids follow the sorted patient/slice order, so they are reproducible)
    image_ids = [f"real_{i:06d}" for i in range(len(index))]
    rel_dir = image_dir.relative_to(root)
    df = pd.DataFrame(
        {
            "image_id": image_ids,
            "image_path": [
                (rel_dir / LABEL_NAMES[lab] / f"{iid}.png").as_posix() for iid, lab in zip(image_ids, index["label"])
            ],
            "label": index["label"].astype(int),
            "source": "real",
            "split": "",
            "patient_id": index["patient_id"],
            "generation_run_id": "",
            "quality_status": "not_applicable",
            "slice_num": index["slice_num"].astype(int),
        }
    )

    # 4. patient-level split
    df = patient_level_split(df, cfg["data"]["split_ratios"], cfg["project"]["seed"],
                             stratify=cfg["data"]["stratify_by_label"])

    # 5. processed PNGs
    for raw_path, pid, rel_path in zip(raw_paths, df["patient_id"], df["image_path"]):
        save_grayscale(preprocess_image(raw_path, size, cfg, scale_max=scales[pid]), root / rel_path)

    # 6. near-duplicates across splits (safety net for mislabelled patient ids)
    threshold = cfg["data"]["near_duplicate_corr"]
    near = find_cross_split_near_duplicates(df, root, threshold)
    if near.empty:
        logger.info("Near-duplicate check: no val/test slice has pixel correlation >= %.2f with a train slice", threshold)
    else:
        logger.warning("Removing %d val/test slice(s) with pixel correlation >= %.2f to a train slice:\n%s",
                       len(near), threshold, near.to_string(index=False))
        drop = df["image_id"].isin(near["image_id"])
        for rel_path in df.loc[drop, "image_path"]:
            (root / rel_path).unlink(missing_ok=True)
        df = df[~drop].reset_index(drop=True)

    # 7. validated manifest
    out_path = manifest_path(cfg, "real", root=root)
    write_manifest(df, out_path)
    logger.info("Wrote %d rows to %s\n%s", len(df), out_path, split_summary(df).to_string())
    return df
