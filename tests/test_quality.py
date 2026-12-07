"""Tests for Member 4: autoencoder, metrics, training and filtering. CPU, dummy data, tiny models."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neurogen.common.config import load_config, manifest_path
from neurogen.common.dummy_data import make_smoke_dataset
from neurogen.common.image_io import load_grayscale, pixel_hash, save_grayscale
from neurogen.common.manifest import read_manifest, validate_manifest, write_manifest
from neurogen.common.provenance import ProvenanceError
from neurogen.common.seed import set_seed
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker, load_checkpoint
from neurogen.quality import filter as quality_filter
from neurogen.quality.autoencoder import ConvAutoencoder, num_blocks
from neurogen.quality.filter import assess_and_filter
from neurogen.quality.metrics import (
    array_hash,
    frechet_distance,
    mean_pairwise_ssim,
    nearest_by_ssim,
    per_image_mse,
)
from neurogen.quality.train import train_autoencoder

# --- metrics ------------------------------------------------------------------------------


def test_per_image_mse() -> None:
    x = torch.zeros(3, 1, 8, 8)
    y = x.clone()
    y[1] += 0.5
    assert torch.allclose(per_image_mse(x, y), torch.tensor([0.0, 0.25, 0.0]))
    with pytest.raises(ValueError):
        per_image_mse(x, torch.zeros(3, 1, 4, 4))


def test_frechet_distance_of_a_set_to_itself_is_zero() -> None:
    a = np.random.default_rng(0).normal(size=(200, 8))
    assert frechet_distance(a, a) == pytest.approx(0.0, abs=1e-6)


def test_frechet_distance_grows_with_a_mean_shift() -> None:
    a = np.random.default_rng(0).normal(size=(500, 4))
    shifted = a + np.array([3.0, 0.0, 0.0, 0.0])  # same covariance, mean moved by 3
    assert frechet_distance(a, shifted) == pytest.approx(9.0, rel=1e-6)
    b = np.random.default_rng(1).normal(scale=2.0, size=(500, 4))
    assert frechet_distance(a, b) > 1.0


def test_array_hash_matches_pixel_hash_of_the_png(tmp_path: Path) -> None:
    image = np.random.default_rng(0).integers(0, 256, (16, 16), dtype=np.uint8)
    save_grayscale(image, tmp_path / "x.png")
    assert array_hash(image) == pixel_hash(tmp_path / "x.png")
    assert array_hash(image) != array_hash(255 - image)


def test_nearest_by_ssim_finds_the_copy() -> None:
    rng = np.random.default_rng(0)
    refs = rng.integers(0, 256, (10, 16, 16), dtype=np.uint8)
    ref_lat = rng.normal(size=(10, 4))
    queries = refs[[7, 2]]
    best, index = nearest_by_ssim(queries, ref_lat[[7, 2]], refs, ref_lat, top_k=3)
    assert list(index) == [7, 2]
    assert np.allclose(best, 1.0)


def test_mean_pairwise_ssim_is_one_for_copies_and_low_for_noise() -> None:
    rng = np.random.default_rng(0)
    copies = np.repeat(rng.integers(0, 256, (1, 16, 16), dtype=np.uint8), 5, axis=0)
    noise = rng.integers(0, 256, (5, 16, 16), dtype=np.uint8)
    assert mean_pairwise_ssim(copies, 20, seed=0) == pytest.approx(1.0)
    assert mean_pairwise_ssim(noise, 20, seed=0) < 0.2


# --- autoencoder --------------------------------------------------------------------------


def _tiny(cfg: dict, image_size: int = 64) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["project"]["image_size"] = image_size
    cfg["quality"].update(latent_dim=8, base_channels=4)
    return cfg


@pytest.mark.parametrize(("size", "blocks"), [(64, 4), (128, 5)])
def test_autoencoder_shapes(cfg: dict, size: int, blocks: int) -> None:
    cfg = _tiny(cfg, size)
    assert num_blocks(size) == blocks
    model = ConvAutoencoder(cfg)
    x = torch.rand(2, 1, size, size) * 2 - 1
    assert model.encode(x).shape == (2, 8)
    out = model(x)
    assert out.shape == x.shape
    assert out.min() >= -1 and out.max() <= 1


# --- training and filtering on dummy data -------------------------------------------------


@pytest.fixture
def qa_cfg(tmp_path: Path) -> dict:
    """Smoke profile, tiny autoencoder, dummy real.csv and runs inside tmp_path.

    Keeps the real filter thresholds (the smoke profile switches them off) so the filter tests test them.
    """
    cfg = load_config(profile="smoke")
    real_q = load_config()["quality"]
    cfg["quality"].update(recon_error_percentile=real_q["recon_error_percentile"],
                          min_ssim_to_train=real_q["min_ssim_to_train"])
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["quality"].update(latent_dim=8, base_channels=8, epochs=5, batch_size=8, diversity_pairs=20)
    make_smoke_dataset(cfg, root=tmp_path, n_patients=20, images_per_patient=4)
    return cfg


def _fake_generator_run(cfg: dict, root: Path, fraction: float, images: dict[int, np.ndarray]) -> Path:
    """A GAN train + sample run (provenance only) whose 'samples' are the given images per label."""
    real = read_manifest(manifest_path(cfg, "real", root=root))
    subset = subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])
    train = RunTracker(cfg, "gan", name=f"train_f{fraction:g}", use_tensorboard=False)
    train.save_training_data(subset)
    ckpt = train.save_checkpoint({"generator": {}}, epoch=0, step=0, name="best")
    sample = RunTracker(cfg, "gan", name="sample", use_tensorboard=False)
    sample.inherit_training_data(ckpt)

    rows = []
    for label, batch in images.items():
        for i, image in enumerate(batch):
            image_id = f"{sample.run_id}_{label}_{i:04d}"
            rel = Path("synthetic") / f"{image_id}.png"
            save_grayscale(image, root / rel)
            rows.append({"image_id": image_id, "image_path": rel.as_posix(), "label": label, "source": "gan",
                         "split": "train", "patient_id": "", "generation_run_id": sample.run_id,
                         "quality_status": "pending"})
    path = manifest_path(cfg, "gan", fraction=fraction, root=root)
    write_manifest(pd.DataFrame(rows), path)
    return path


def _images(df: pd.DataFrame, root: Path) -> np.ndarray:
    return np.stack([load_grayscale(root / p) for p in df["image_path"]])


@pytest.fixture
def scored(qa_cfg: dict, tmp_path: Path):
    """Train a tiny autoencoder, then score a manifest of known good, noise and copied images."""
    cfg, root = qa_cfg, tmp_path
    set_seed(0)
    ae_run = train_autoencoder(cfg, root=root)
    real = read_manifest(manifest_path(cfg, "real", root=root))
    train = subsample_train_patients(real, 1.0, cfg["experiments"]["subset_seed"])
    val = real[real["split"] == "val"]
    rng = np.random.default_rng(0)
    images, kinds = {}, {}
    for label in (0, 1):
        good = _images(val[val["label"] == label], root)  # real images the generator never saw
        noise = rng.integers(0, 256, (4, 64, 64), dtype=np.uint8)
        copies = _images(train[train["label"] == label].head(3), root)  # memorised training images
        images[label] = np.concatenate([good, noise, copies])
        kinds[label] = ["good"] * len(good) + ["noise"] * 4 + ["copy"] * 3
    path = _fake_generator_run(cfg, root, 1.0, images)
    result = assess_and_filter(cfg, path, root=root)
    result["kind"] = kinds[0] + kinds[1]
    return cfg, root, path, result, ae_run


def test_train_autoencoder_writes_a_complete_run(qa_cfg: dict, tmp_path: Path) -> None:
    qa_cfg["quality"].update(real_fraction=0.5, epochs=2)
    run_id = train_autoencoder(qa_cfg, root=tmp_path)
    run_dir = Path(qa_cfg["paths"]["runs_dir"]) / "quality" / run_id
    assert run_id.endswith("_train_f0.5")
    assert load_checkpoint(run_dir / "checkpoints" / "best.pt")["epoch"] in (1, 2)
    assert load_checkpoint(run_dir / "checkpoints" / "last.pt")["epoch"] == 2

    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert set(metrics.loc[metrics["name"] == "recon_mse", "split"]) == {"train", "val"}
    used = read_manifest(run_dir / "training_data.csv")
    real = read_manifest(manifest_path(qa_cfg, "real", root=tmp_path))
    assert set(used["split"]) == {"train"}
    assert set(used["patient_id"]) < set(real.loc[real["split"] == "train", "patient_id"])


def test_filter_sanity_checks(scored) -> None:
    _, _, _, result, _ = scored
    by_kind = result.groupby("kind")
    assert (by_kind.get_group("noise")["quality_status"] == "rejected").all()
    copies = by_kind.get_group("copy")
    assert copies["is_duplicate"].all() and (copies["quality_status"] == "rejected").all()
    assert copies["reject_reason"].str.contains("duplicate").all()
    good = by_kind.get_group("good")
    assert (good["quality_status"] == "passed").mean() >= 0.7  # real images mostly pass
    assert not good["is_duplicate"].any()


def test_filter_writes_a_valid_scored_manifest_and_report(scored) -> None:
    cfg, root, path, result, ae_run = scored
    manifest = read_manifest(path)
    validate_manifest(manifest, root=root, check_files=True)
    assert set(manifest["quality_status"]) <= {"passed", "rejected"}
    for col in ("recon_error", "max_ssim_to_train", "nearest_train_image_id", "is_duplicate", "quality_run_id"):
        assert col in manifest.columns
    assert set(manifest["quality_run_id"]) == {ae_run}
    assert (read_manifest(path.with_name(f"{path.stem}_unscored.csv"))["quality_status"] == "pending").all()

    reports = list((Path(cfg["paths"]["runs_dir"]) / "quality").glob("*/quality_report.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report["autoencoder_run_id"] == ae_run
    assert set(report["per_label"]) == {"non_tumor", "tumor"}
    assert "NOT comparable with published FID" in report["note"]
    assert 0 <= report["real_val_sanity_pass_rate"] <= 1
    assert (reports[0].parent / "figures" / "score_histograms.png").is_file()


def test_rescoring_starts_from_the_original_and_is_stable(scored) -> None:
    cfg, root, path, _, _ = scored
    first = read_manifest(path)
    assess_and_filter(cfg, path, root=root)
    second = read_manifest(path)
    pd.testing.assert_series_equal(first["quality_status"], second["quality_status"])
    pd.testing.assert_series_equal(first["recon_error"], second["recon_error"])


def test_filter_never_loads_test_images(qa_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    train_autoencoder(qa_cfg, root=tmp_path)
    real = read_manifest(manifest_path(qa_cfg, "real", root=tmp_path))
    path = _fake_generator_run(qa_cfg, tmp_path, 1.0, {0: _images(real[real["label"] == 0].head(3), tmp_path)})
    loaded: list[str] = []
    original = quality_filter.load_grayscale
    monkeypatch.setattr(quality_filter, "load_grayscale", lambda p: loaded.append(Path(p).name) or original(p))
    assess_and_filter(qa_cfg, path, root=tmp_path)
    test_files = {Path(p).name for p in real.loc[real["split"] == "test", "image_path"]}
    assert loaded and not test_files & set(loaded)


def test_filter_refuses_an_autoencoder_that_saw_more_patients(qa_cfg: dict, tmp_path: Path) -> None:
    ae_run = train_autoencoder(qa_cfg, root=tmp_path)  # fraction 1.0
    ckpt = Path(qa_cfg["paths"]["runs_dir"]) / "quality" / ae_run / "checkpoints" / "best.pt"
    real = read_manifest(manifest_path(qa_cfg, "real", root=tmp_path))
    path = _fake_generator_run(qa_cfg, tmp_path, 0.5, {0: _images(real[real["label"] == 0].head(3), tmp_path)})
    with pytest.raises(ProvenanceError):
        assess_and_filter(qa_cfg, path, root=tmp_path, autoencoder_checkpoint=ckpt)


def test_decide_without_realism_check_only_applies_the_other_rules() -> None:
    """recon_error_percentile: null (smoke profile) switches the realism check off."""
    thresholds = {"recon_error": None, "min_ssim_to_train": 0.2}
    reasons = quality_filter.decide(np.array([9.0, 9.0, 9.0]), np.array([0.5, 0.1, 0.5]),
                                    np.array([False, False, True]), thresholds)
    assert reasons == ["", "low_ssim", "duplicate"]


def test_smoke_profile_lets_untrained_gan_images_pass() -> None:
    """A 1-epoch smoke GAN makes noise; the smoke profile must not filter it all away."""
    q = load_config(profile="smoke")["quality"]
    assert q["recon_error_percentile"] is None and q["min_ssim_to_train"] == 0.0
    assert load_config()["quality"]["recon_error_percentile"] == 95  # real runs keep the check
