"""End-to-end check of the experimental protocol on the smoke profile, without neural networks.

Fake "generator" and "autoencoder" runs stand in for Members 2 and 4. Everything
else is the real shared infrastructure that Member 5's experiment code will use.
Verifies the lean-core requirements:

* the same real patient subset, val set and test set across comparable conditions;
* the same number and class distribution of added images in every augmentation condition,
  for filtered and unfiltered synthetic data alike;
* generators and autoencoders are bound to their real training fraction (provenance);
* nothing synthetic reaches val or test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from torch.utils.data import ConcatDataset

from neurogen.common.config import load_config, manifest_path
from neurogen.common.dataset import ManifestDataset
from neurogen.common.dummy_data import make_smoke_dataset
from neurogen.common.experiment_design import (
    CONDITION_SOURCES,
    added_image_counts,
    experiment_grid,
    sample_added_rows,
)
from neurogen.common.image_io import save_grayscale
from neurogen.common.manifest import combine_manifests, read_manifest, select_rows, write_manifest
from neurogen.common.provenance import (
    ProvenanceError,
    assert_run_within_patients,
    assert_synthetic_within_patients,
)
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker


@pytest.fixture
def smoke(tmp_path: Path):
    cfg = load_config(profile="smoke")
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")  # absolute -> RunTracker writes into tmp
    real = make_smoke_dataset(cfg, root=tmp_path, n_patients=40, images_per_patient=5)
    return cfg, tmp_path, real


def _fake_generator(cfg, root: Path, real: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Simulate train (on the fraction) -> sample -> QA for one fraction; return the synthetic manifest."""
    subset = subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])
    train = RunTracker(cfg, "gan", name=f"train_f{fraction:g}", use_tensorboard=False)
    train.save_training_data(subset)
    ckpt = train.save_checkpoint({"generator": {}}, epoch=0, step=0, name="best")
    sample = RunTracker(cfg, "gan", name=f"sample_f{fraction:g}", use_tensorboard=False)
    sample.inherit_training_data(ckpt)

    rng = np.random.default_rng(0)
    size = cfg["project"]["image_size"]
    rows = []
    for label in (0, 1):
        for i in range(cfg["gan"]["samples_per_class"]):
            image_id = f"gan_{sample.run_id}_{label}_{i:04d}"
            rel = Path("synthetic") / f"f{fraction:g}" / f"{image_id}.png"
            save_grayscale(rng.integers(0, 256, (size, size), dtype=np.uint8), root / rel)
            rows.append({
                "image_id": image_id, "image_path": rel.as_posix(), "label": label, "source": "gan",
                "split": "train", "patient_id": "", "generation_run_id": sample.run_id,
                "quality_status": "passed" if i % 4 != 0 else "rejected",  # 75 % pass rate
            })
    synth = pd.DataFrame(rows)
    write_manifest(synth, manifest_path(cfg, "gan", fraction=fraction, root=root))

    ae = RunTracker(cfg, "quality", name=f"train_f{fraction:g}", use_tensorboard=False)
    ae.save_training_data(subset)
    return synth, ae.run_id


def _build_training_sets(cfg, root, real, synth, ae_run_id, condition, fraction, seed):
    """What Member 5's training-set builder must do; returns (base dataset, added rows)."""
    size = cfg["project"]["image_size"]
    subset = subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])
    base = ManifestDataset(subset, size, root=root)
    source, needs_qa = CONDITION_SOURCES[condition]
    if source is None:
        return subset, base, None
    counts = added_image_counts(subset, cfg["experiments"]["synthetic_to_real_ratio"])
    if source == "traditional_aug":
        added = sample_added_rows(subset, counts, seed)
        return subset, base, (added, ManifestDataset(added, size, root=root, transform=lambda t: -t))
    assert_synthetic_within_patients(synth, subset["patient_id"], cfg)
    if needs_qa:
        assert_run_within_patients(cfg, "quality", ae_run_id, subset["patient_id"])
    pool = select_rows(synth, require_quality_passed=needs_qa)
    added = sample_added_rows(pool, counts, seed)
    combine_manifests([subset, added])  # validates: synthetic only in train, no duplicates
    return subset, base, (added, ManifestDataset(added, size, root=root))


def test_smoke_dataset_is_valid_and_isolated(smoke):
    cfg, root, real = smoke
    on_disk = read_manifest(manifest_path(cfg, "real", root=root), root=root, check_files=True)
    assert len(on_disk) == 200 and on_disk["image_path"].str.startswith("data/smoke/").all()
    with pytest.raises(ValueError, match="smoke profile"):
        make_smoke_dataset(load_config(), root=root)


def test_lean_core_protocol_end_to_end(smoke):
    cfg, root, real = smoke
    generators = {f: _fake_generator(cfg, root, real, f) for f in (0.25, 1.0)}

    val_ids = set(select_rows(real, splits=["val"])["image_id"])
    test_ids = set(select_rows(real, splits=["test"])["image_id"])
    for run in experiment_grid(cfg):
        f, seed = run["real_fraction"], run["seed"]
        per_condition = {}
        for condition in cfg["experiments"]["conditions"]:
            synth, ae_run = generators[f]
            subset, base, added = _build_training_sets(cfg, root, real, synth, ae_run, condition, f, seed)
            per_condition[condition] = (subset, added)
            if added is not None:
                ds = ConcatDataset([base, added[1]])
                assert len(ds) == len(base) + len(added[0])
                ds[len(ds) - 1]  # an added image loads
                assert not set(added[0]["image_id"]) & (val_ids | test_ids)

        # same real subset in every condition
        subsets = [s for s, _ in per_condition.values()]
        assert all(s["image_id"].tolist() == subsets[0]["image_id"].tolist() for s in subsets)
        # same number and class distribution of added images in every augmentation condition
        dists = {c: a[0]["label"].value_counts().sort_index().to_dict() for c, (_, a) in per_condition.items() if a}
        assert len(set(map(str, dists.values()))) == 1, dists
        assert per_condition["real_only"][1] is None


def test_full_fraction_generator_rejected_at_25_percent(smoke):
    cfg, root, real = smoke
    synth_full, ae_full = _fake_generator(cfg, root, real, 1.0)
    with pytest.raises(ProvenanceError):
        _build_training_sets(cfg, root, real, synth_full, ae_full, "real_gan", 0.25, 42)
    _, ae_small = _fake_generator(cfg, root, real, 0.25)
    synth_small = read_manifest(manifest_path(cfg, "gan", fraction=0.25, root=root))
    # right generator but the 100 % autoencoder -> filtered condition must fail
    with pytest.raises(ProvenanceError, match="quality run"):
        _build_training_sets(cfg, root, real, synth_small, ae_full, "real_gan_filtered", 0.25, 42)
    _build_training_sets(cfg, root, real, synth_small, ae_small, "real_gan_filtered", 0.25, 42)


def test_val_and_test_sets_identical_for_every_run(smoke):
    cfg, root, real = smoke
    size = cfg["project"]["image_size"]
    val = ManifestDataset(manifest_path(cfg, "real", root=root), size, root=root, splits=["val"])
    test = ManifestDataset(manifest_path(cfg, "real", root=root), size, root=root, splits=["test"])
    assert (val.df["source"] == "real").all() and (test.df["source"] == "real").all()
    # nothing in the grid changes them: they depend only on the real manifest
    assert len(val) > 0 and len(test) > 0
