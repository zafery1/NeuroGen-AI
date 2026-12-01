"""Tests for neurogen.data.preprocess on a tiny fake LGG folder (no real data)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from neurogen.common.config import load_config
from neurogen.common.image_io import save_grayscale
from neurogen.common.manifest import find_cross_split_duplicates, read_manifest
from neurogen.data.preprocess import (
    build_raw_index,
    find_cross_split_near_duplicates,
    load_flair,
    patient_intensity_scale,
    preprocess_image,
    run_preprocessing,
)

SIZE = 256
TUMOR_SLICES = {4, 5, 6}  # 1-based slice numbers that get a tumor in every fake patient


def _disk(cy: int = SIZE // 2, cx: int = SIZE // 2, r: int = 90, size: int = SIZE) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    return (yy - cy) ** 2 + (xx - cx) ** 2 < r**2


def _write_slice(folder: Path, pid: str, s: int, flair: np.ndarray, tumor: bool) -> None:
    """3-channel LGG-style slice with distinct channel values, plus its mask."""
    rgb = np.zeros((SIZE, SIZE, 3), np.uint8)
    rgb[..., 0] = (flair > 0) * 10   # pre-contrast: constant, so a wrong channel is obvious
    rgb[..., 1] = flair              # FLAIR
    rgb[..., 2] = (flair > 0) * 200  # post-contrast
    mask = np.zeros((SIZE, SIZE), np.uint8)
    if tumor:
        mask[110:140, 110:140] = 255
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(folder / f"{pid}_{s}.tif")
    Image.fromarray(mask).save(folder / f"{pid}_{s}_mask.tif")


def make_fake_lgg(raw_dir: Path, n_patients: int = 10, n_slices: int = 11, seed: int = 0) -> None:
    """Fake ``kaggle_3m`` folder. Slice 1 of every patient is blank (no brain).

    ``n_slices >= 10`` so a text sort ("10" < "2") would break the expected order.
    """
    rng = np.random.default_rng(seed)
    for k in range(n_patients):
        pid = f"TCGA_{['CS', 'DU', 'HT'][k % 3]}_{1000 + k}_20000101"
        bright = int(rng.integers(60, 120))  # patients differ in overall brightness
        # patients differ in head position and size, so different patients are not near-duplicates
        disk = _disk(cy=SIZE // 2 + int(rng.integers(-25, 26)), cx=SIZE // 2 + int(rng.integers(-25, 26)),
                     r=int(rng.integers(60, 100)))
        for s in range(1, n_slices + 1):
            flair = np.zeros((SIZE, SIZE), np.uint8)
            if s != 1:
                flair[disk] = rng.integers(30, bright, int(disk.sum()))
                if s in TUMOR_SLICES:
                    flair[110:140, 110:140] = 220
            _write_slice(raw_dir / "kaggle_3m" / pid, pid, s, flair, s in TUMOR_SLICES)
    # the Kaggle download's nested duplicate copy must be ignored
    (raw_dir / "lgg-mri-segmentation" / "kaggle_3m" / "TCGA_XX_9999_20000101").mkdir(parents=True)


@pytest.fixture
def fake_cfg(cfg: dict, tmp_path: Path) -> dict:
    make_fake_lgg(tmp_path / "raw")
    cfg["paths"]["raw_dir"] = str(tmp_path / "raw")
    return cfg


# --- build_raw_index -------------------------------------------------------------------------

def test_raw_index_rows_labels_and_order(fake_cfg):
    idx = build_raw_index(fake_cfg)
    assert len(idx) == 10 * 11
    assert list(idx.columns) == ["raw_path", "mask_path", "patient_id", "slice_num", "label"]
    assert idx["patient_id"].nunique() == 10  # nested duplicate copy ignored
    first = idx[idx["patient_id"] == idx["patient_id"].iloc[0]]
    assert first["slice_num"].tolist() == list(range(1, 12))  # numeric, not text, order
    assert set(first.loc[first["label"] == 1, "slice_num"]) == TUMOR_SLICES
    assert idx.equals(build_raw_index(fake_cfg))  # deterministic


def test_raw_index_missing_mask_raises(fake_cfg, tmp_path):
    next((tmp_path / "raw" / "kaggle_3m").glob("*/*_3_mask.tif")).unlink()
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        build_raw_index(fake_cfg)


def test_raw_index_missing_folder_raises(cfg, tmp_path):
    cfg["paths"]["raw_dir"] = str(tmp_path / "nothing_here")
    with pytest.raises(FileNotFoundError, match="kaggle_3m"):
        build_raw_index(cfg)


# --- load_flair / scaling / preprocess_image -------------------------------------------------

def _one_slice(tmp_path: Path) -> Path:
    return next((tmp_path / "raw" / "kaggle_3m").glob("*/*_5.tif"))


def test_load_flair_takes_channel_1(fake_cfg, tmp_path):
    flair = load_flair(_one_slice(tmp_path))
    assert flair.dtype == np.uint8 and flair.shape == (SIZE, SIZE)
    assert flair[125, 125] == 220            # tumor value only exists in the FLAIR channel
    assert flair[0, 0] == 0


def test_patient_scale_is_percentile_of_brain_pixels(fake_cfg, tmp_path):
    paths = sorted(_one_slice(tmp_path).parent.glob("*[0-9].tif"))
    flair = np.concatenate([load_flair(p).ravel() for p in paths])
    brain = flair[flair > fake_cfg["data"]["brain_threshold"]]
    expected = np.percentile(brain, fake_cfg["data"]["patient_percentile"])
    assert patient_intensity_scale(paths, fake_cfg) == pytest.approx(expected)


@pytest.mark.parametrize("size", [64, 128])
def test_preprocess_image_shape_dtype_range(fake_cfg, tmp_path, size):
    out = preprocess_image(_one_slice(tmp_path), size, fake_cfg, scale_max=110.0)
    assert out.shape == (size, size) and out.dtype == np.uint8
    assert out[0, 0] == 0          # background stays black
    assert out.max() == 255        # bright end reaches the top of the range


def test_preprocess_image_none_keeps_raw_values(fake_cfg, tmp_path):
    fake_cfg["data"]["intensity_normalization"] = "none"
    path = _one_slice(tmp_path)
    assert np.array_equal(preprocess_image(path, SIZE, fake_cfg), load_flair(path))


def test_preprocess_image_requires_scale(fake_cfg, tmp_path):
    with pytest.raises(ValueError, match="scale_max"):
        preprocess_image(_one_slice(tmp_path), 64, fake_cfg)


def test_preprocess_image_rejects_unknown_mode(fake_cfg, tmp_path):
    fake_cfg["data"]["intensity_normalization"] = "minmax"
    with pytest.raises(ValueError, match="Unsupported"):
        preprocess_image(_one_slice(tmp_path), 64, fake_cfg, scale_max=100.0)


# --- run_preprocessing -----------------------------------------------------------------------

def test_run_preprocessing_writes_valid_manifest(fake_cfg, tmp_path):
    df = run_preprocessing(fake_cfg, root=tmp_path)
    csv = tmp_path / "data" / "manifests" / "64" / "real.csv"
    m = read_manifest(csv)  # validates schema and leakage rules
    assert len(m) == len(df) == 10 * 10  # blank slice 1 dropped for every patient
    assert "slice_num" in m.columns and 1 not in set(m["slice_num"])
    assert (m.groupby("patient_id")["split"].nunique() == 1).all()
    assert all(set(g["label"]) == {0, 1} for _, g in m.groupby("split"))
    assert find_cross_split_duplicates(m, tmp_path).empty
    png = np.asarray(Image.open(tmp_path / m["image_path"].iloc[0]))
    assert png.shape == (64, 64) and png.dtype == np.uint8


def test_run_preprocessing_keeps_empty_slices_when_disabled(fake_cfg, tmp_path):
    fake_cfg["data"]["drop_empty_slices"] = False
    df = run_preprocessing(fake_cfg, root=tmp_path)
    assert len(df) == 10 * 10 + 1  # blanks are exact duplicates: one kept, nine removed


def test_run_preprocessing_is_byte_identical(fake_cfg, tmp_path):
    csv = tmp_path / "data" / "manifests" / "64" / "real.csv"
    run_preprocessing(fake_cfg, root=tmp_path)
    first = hashlib.sha256(csv.read_bytes()).hexdigest()
    run_preprocessing(fake_cfg, root=tmp_path)
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == first


def test_64_and_128_share_splits(tmp_path):
    make_fake_lgg(tmp_path / "raw")
    frames = {}
    for size in (64, 128):
        cfg = load_config(overrides=[f"project.image_size={size}"])
        cfg["paths"] = {k: str(tmp_path / v) for k, v in cfg["paths"].items()}
        cfg["paths"]["raw_dir"] = str(tmp_path / "raw")
        frames[size] = run_preprocessing(cfg, root=tmp_path)
    cols = ["image_id", "patient_id", "slice_num", "split", "label"]
    assert frames[64][cols].equals(frames[128][cols])


# --- near-duplicate check --------------------------------------------------------------------

def test_near_duplicates_flag_copies_only(tmp_path):
    rng = np.random.default_rng(0)
    brain = np.zeros((64, 64), np.uint8)
    brain[_disk(32, 30, 20, size=64)] = rng.integers(60, 200, int(_disk(32, 30, 20, size=64).sum()))
    near_copy = brain.copy()
    near_copy[10, 10] = 5                                        # tiny change: still a near-duplicate
    other = np.zeros((64, 64), np.uint8)
    other[_disk(20, 44, 12, size=64)] = 150                      # different head
    images = {"a": (brain, "train", "p1"), "b": (near_copy, "val", "p2"),
              "c": (other, "test", "p3"), "d": (np.zeros((64, 64), np.uint8), "val", "p4")}
    rows = []
    for iid, (img, split, pid) in images.items():
        save_grayscale(img, tmp_path / f"{iid}.png")
        rows.append({"image_id": iid, "image_path": f"{iid}.png", "split": split, "patient_id": pid})
    near = find_cross_split_near_duplicates(pd.DataFrame(rows), tmp_path, threshold=0.98)
    assert near["image_id"].tolist() == ["b"]                    # blank and different images not flagged
    assert near["train_image_id"].tolist() == ["a"] and near["train_patient_id"].tolist() == ["p1"]


def test_run_preprocessing_removes_flagged_eval_rows(fake_cfg, tmp_path):
    fake_cfg["data"]["near_duplicate_corr"] = -1.0               # flags every val/test slice
    df = run_preprocessing(fake_cfg, root=tmp_path)
    assert set(df["split"]) == {"train"}
    m = read_manifest(tmp_path / "data" / "manifests" / "64" / "real.csv")
    assert len(m) == len(df)
    assert len(list((tmp_path / "data" / "processed" / "64").rglob("*.png"))) == len(df)  # removed PNGs deleted


def test_run_preprocessing_keeps_distinct_patients(fake_cfg, tmp_path):
    df = run_preprocessing(fake_cfg, root=tmp_path)
    assert set(df["split"]) == {"train", "val", "test"}         # default threshold removes nothing here
