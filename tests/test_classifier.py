"""Classifier, metrics, training-set builder, experiments, analysis, Grad-CAM, dashboard.

Everything runs on CPU on tiny dummy data. Fake generator / autoencoder runs stand in
for the real ones, exactly like tests/test_smoke_pipeline.py.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from neurogen.classifier.analysis import (
    VARIANCE_CAVEAT,
    CountMismatchError,
    check_count_matching,
    markdown_report,
    paired_differences,
    summarize,
)
from neurogen.classifier.evaluate import compute_metrics
from neurogen.classifier.experiments import load_results, results_path, run_experiments
from neurogen.classifier.gradcam import GradCAM, overlay, select_examples
from neurogen.classifier.model import build_classifier
from neurogen.classifier.shortcut import band_auroc, position_baseline, relative_position
from neurogen.classifier.training_set import (
    QUALITY_RUN_COLUMN,
    build_dataset,
    build_eval_dataset,
    plan_training_set,
)
from neurogen.common.config import REPO_ROOT, load_config, manifest_path
from neurogen.common.dummy_data import make_smoke_dataset
from neurogen.common.experiment_design import InsufficientImagesError, MissingManifestError
from neurogen.common.image_io import save_grayscale
from neurogen.common.manifest import read_manifest, write_manifest
from neurogen.common.provenance import ProvenanceError
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker

FRACTIONS = (0.25, 1.0)


# ----------------------------------------------------------------------------------------------
# fixtures: a smoke-profile world inside tmp_path, with fake generators and autoencoders
# ----------------------------------------------------------------------------------------------

def _fake_generator(cfg, root: Path, real: pd.DataFrame, fraction: float, samples_per_class: int = 40,
                    pass_every: int = 4, write_quality_run_id: bool = False, ae_fraction: float | None = None,
                    status: str | None = None):
    """Train(fake) -> sample -> QA for one fraction; writes the synthetic manifest. Returns (manifest, ae_run_id)."""
    subset = subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])
    train = RunTracker(cfg, "gan", name=f"train_f{fraction:g}", use_tensorboard=False)
    train.save_training_data(subset)
    ckpt = train.save_checkpoint({"generator": {}}, epoch=0, step=0, name="best")
    sample = RunTracker(cfg, "gan", name=f"sample_f{fraction:g}", use_tensorboard=False)
    sample.inherit_training_data(ckpt)

    ae_subset = subsample_train_patients(real, ae_fraction or fraction, cfg["experiments"]["subset_seed"])
    ae = RunTracker(cfg, "quality", name=f"train_f{(ae_fraction or fraction):g}", use_tensorboard=False)
    ae.save_training_data(ae_subset)

    rng = np.random.default_rng(int(fraction * 100))
    size = cfg["project"]["image_size"]
    rows = []
    for label in (0, 1):
        for i in range(samples_per_class):
            image_id = f"gan_{sample.run_id}_{label}_{i:04d}"
            rel = Path("data/smoke/synthetic") / f"f{fraction:g}" / f"{image_id}.png"
            save_grayscale(rng.integers(0, 256, (size, size), dtype=np.uint8), root / rel)
            rows.append({
                "image_id": image_id, "image_path": rel.as_posix(), "label": label, "source": "gan",
                "split": "train", "patient_id": "", "generation_run_id": sample.run_id,
                "quality_status": status or ("passed" if i % pass_every != 0 else "rejected"),
            })
    synth = pd.DataFrame(rows)
    if write_quality_run_id:
        synth[QUALITY_RUN_COLUMN] = ae.run_id
    write_manifest(synth, manifest_path(cfg, "gan", fraction=fraction, root=root))
    return synth, ae.run_id


@pytest.fixture
def world(tmp_path: Path):
    cfg = load_config(profile="smoke")
    # absolute paths -> everything (runs, results) lands in tmp_path, never in the repo
    cfg["paths"] = {k: str(tmp_path / v) for k, v in cfg["paths"].items()}
    cfg["project"]["log_level"] = "WARNING"
    real = make_smoke_dataset(cfg, root=tmp_path, n_patients=16, images_per_patient=3)
    real["slice_num"] = real.groupby("patient_id").cumcount() + 1  # like LGG's real.csv
    write_manifest(real, manifest_path(cfg, "real", root=tmp_path))
    return cfg, tmp_path, real


@pytest.fixture
def world_with_generators(world):
    cfg, root, real = world
    for f in FRACTIONS:
        _fake_generator(cfg, root, real, f, write_quality_run_id=True)
    return cfg, root, real


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", [64, 128])
def test_model_output_shape(cfg, size):
    cfg["project"]["image_size"] = size
    model = build_classifier(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(3, 1, size, size))
    assert out.shape == (3, 2)


def test_model_stem_choice(cfg):
    m64 = build_classifier(cfg)
    assert m64.conv1.in_channels == 1 and m64.conv1.kernel_size == (3, 3) and m64.conv1.stride == (1, 1)
    assert isinstance(m64.maxpool, torch.nn.Identity)
    cfg["project"]["image_size"] = 128
    m128 = build_classifier(cfg)
    assert m128.conv1.in_channels == 1 and m128.conv1.kernel_size == (7, 7)
    assert isinstance(m128.maxpool, torch.nn.MaxPool2d)


def test_no_pretrained_weights(cfg, monkeypatch):
    def _no_download(*a, **k):
        raise AssertionError("tried to download pretrained weights")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", _no_download)
    torch.manual_seed(0)
    a = build_classifier(cfg)
    torch.manual_seed(1)
    b = build_classifier(cfg)
    assert not torch.equal(a.layer1[0].conv1.weight, b.layer1[0].conv1.weight)  # random init, not a fixed checkpoint
    cfg["classifier"]["pretrained"] = True
    with pytest.raises(ValueError, match="pretrained"):
        build_classifier(cfg)


# ----------------------------------------------------------------------------------------------
# metrics (hand-computed)
# ----------------------------------------------------------------------------------------------

def test_metrics_hand_computed():
    # preds at 0.5: [0, 1, 0, 1, 1] -> tn=1 fp=1 fn=1 tp=2
    m = compute_metrics([0, 0, 1, 1, 1], [0.1, 0.6, 0.4, 0.8, 0.9])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    # 5 of the 6 (positive, negative) pairs are ranked correctly; 0.4 < 0.6 is the only miss
    assert m["auroc"] == pytest.approx(5 / 6)


def test_metrics_edge_cases():
    m = compute_metrics([0, 1, 1], [0.1, 0.2, 0.3])  # nothing predicted positive
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0 and m["auroc"] == 1.0
    assert math.isnan(compute_metrics([1, 1], [0.7, 0.9])["auroc"])  # one class only
    assert compute_metrics([0, 1], [0.5, 0.5])["tp"] == 1  # threshold is inclusive
    with pytest.raises(ValueError):
        compute_metrics([], [])


# ----------------------------------------------------------------------------------------------
# training-set builder: fractions, leakage, matched counts, provenance
# ----------------------------------------------------------------------------------------------

def test_fractions_respected_and_nested(world_with_generators):
    cfg, root, real = world_with_generators
    train_patients = set(real.loc[real["split"] == "train", "patient_id"])
    small = plan_training_set(cfg, real, "real_only", 0.25, 42, root)
    full = plan_training_set(cfg, real, "real_only", 1.0, 42, root)
    assert set(full.real_subset["patient_id"]) == train_patients
    assert set(small.real_subset["patient_id"]) < set(full.real_subset["patient_id"])
    assert (small.real_subset["split"] == "train").all() and (small.real_subset["source"] == "real").all()
    # the real subset does not depend on the classifier seed or condition (paired comparisons)
    other = plan_training_set(cfg, real, "real_gan", 0.25, 123, root)
    assert other.real_subset["image_id"].tolist() == small.real_subset["image_id"].tolist()


def test_identical_added_counts_across_conditions(world_with_generators):
    cfg, root, real = world_with_generators
    for f in FRACTIONS:
        for seed in (42, 123):
            plans = {c: plan_training_set(cfg, real, c, f, seed, root) for c in cfg["experiments"]["conditions"]}
            assert plans["real_only"].added is None
            counts = {c: (p.n_added(0), p.n_added(1)) for c, p in plans.items() if c != "real_only"}
            assert len(set(counts.values())) == 1, counts
            expected = tuple(int((plans["real_only"].real_subset["label"] == lab).sum()) for lab in (0, 1))
            assert next(iter(counts.values())) == expected  # ratio 1.0


def test_no_synthetic_in_val_or_test(world_with_generators):
    cfg, root, real = world_with_generators
    val = build_eval_dataset(cfg, real, "val", root)
    test = build_eval_dataset(cfg, real, "test", root)
    assert (val.df["source"] == "real").all() and (test.df["source"] == "real").all()
    assert len(val.df) == (real["split"] == "val").sum() and len(test.df) == (real["split"] == "test").sum()
    held_out = set(val.df["image_id"]) | set(test.df["image_id"])
    for c in cfg["experiments"]["conditions"]:
        plan = plan_training_set(cfg, real, c, 1.0, 42, root)
        if plan.added is not None:
            assert not set(plan.added["image_id"]) & held_out
            assert (plan.added["split"] == "train").all()
        assert not set(plan.real_subset["image_id"]) & held_out


def test_traditional_aug_only_augments_added_copies(world_with_generators):
    cfg, root, real = world_with_generators
    plan = plan_training_set(cfg, real, "real_traditional_aug", 1.0, 42, root)
    ds = build_dataset(cfg, plan, root)
    base, added = ds.datasets
    assert base.transform is None and added.transform is not None
    assert set(plan.added["image_id"]) <= set(plan.real_subset["image_id"])
    x, y = ds[len(ds) - 1]
    assert x.shape == (1, 64, 64) and x.min() >= -1 and x.max() <= 1


def test_filtered_uses_only_passed_rows_of_same_generator(world_with_generators):
    cfg, root, real = world_with_generators
    unf = plan_training_set(cfg, real, "real_gan", 0.25, 42, root)
    fil = plan_training_set(cfg, real, "real_gan_filtered", 0.25, 42, root)
    assert (fil.added["quality_status"] == "passed").all()
    assert fil.generation_run_ids == unf.generation_run_ids
    assert fil.autoencoder_run_id and not unf.autoencoder_run_id


def test_full_fraction_generator_rejected_for_25_percent(world):
    cfg, root, real = world
    _fake_generator(cfg, root, real, 1.0)
    # put the 100 % generator's manifest where the 25 % condition looks for its pool
    full = read_manifest(manifest_path(cfg, "gan", fraction=1.0, root=root))
    write_manifest(full, manifest_path(cfg, "gan", fraction=0.25, root=root))
    for condition in ("real_gan", "real_gan_filtered"):
        with pytest.raises(ProvenanceError):
            plan_training_set(cfg, real, condition, 0.25, 42, root)


def test_full_fraction_autoencoder_rejected_for_25_percent(world):
    cfg, root, real = world
    _fake_generator(cfg, root, real, 0.25, write_quality_run_id=True, ae_fraction=1.0)
    plan_training_set(cfg, real, "real_gan", 0.25, 42, root)  # the generator itself is fine
    with pytest.raises(ProvenanceError, match="quality run"):
        plan_training_set(cfg, real, "real_gan_filtered", 0.25, 42, root)


def test_autoencoder_found_by_run_name_without_column(world):
    cfg, root, real = world
    _, ae_run = _fake_generator(cfg, root, real, 0.25, write_quality_run_id=False)
    assert plan_training_set(cfg, real, "real_gan_filtered", 0.25, 42, root).autoencoder_run_id == ae_run


def test_missing_and_unscored_manifests_stop_the_run(world):
    cfg, root, real = world
    with pytest.raises(MissingManifestError, match="train_gan.py"):
        plan_training_set(cfg, real, "real_gan", 0.25, 42, root)
    _fake_generator(cfg, root, real, 0.25, status="pending")
    plan_training_set(cfg, real, "real_gan", 0.25, 42, root)  # unfiltered may use pending rows
    with pytest.raises(MissingManifestError, match="assess_quality.py"):
        plan_training_set(cfg, real, "real_gan_filtered", 0.25, 42, root)


def test_too_small_filtered_pool_is_an_error(world):
    cfg, root, real = world
    _fake_generator(cfg, root, real, 1.0, samples_per_class=30, pass_every=2, write_quality_run_id=True)
    plan_training_set(cfg, real, "real_gan", 1.0, 42, root)
    with pytest.raises(InsufficientImagesError):  # never add fewer images
        plan_training_set(cfg, real, "real_gan_filtered", 1.0, 42, root)


# ----------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------

def _results(**overrides) -> pd.DataFrame:
    rows = []
    for seed, base in zip((42, 123, 456), (0.70, 0.72, 0.74)):
        for cond, delta in (("real_only", 0.0), ("real_gan", 0.05), ("real_traditional_aug", -0.01)):
            added = 0 if cond == "real_only" else 10
            rows.append({"condition": cond, "real_fraction": 0.25, "seed": seed, "n_real_train": 20,
                         "n_added_label_0": added, "n_added_label_1": added, "val_f1": base + delta,
                         "test_f1": base + delta + (0.01 if seed == 42 and cond == "real_gan" else 0),
                         "test_auroc": 0.8 + delta, "test_accuracy": 0.7, "test_precision": 0.7,
                         "test_recall": 0.7})
    return pd.DataFrame(rows)


def test_analysis_paired_differences_and_summary():
    res = _results()
    check_count_matching(res)
    summary = summarize(res)
    row = summary[(summary["condition"] == "real_only")].iloc[0]
    assert row["test_f1_mean"] == pytest.approx(0.72) and row["test_f1_std"] == pytest.approx(0.02)
    assert row["n_seeds"] == 3
    per_seed, paired = paired_differences(res)
    gan = paired[(paired["condition"] == "real_gan") & (paired["metric"] == "test_f1")].iloc[0]
    assert gan["mean_diff"] == pytest.approx((0.06 + 0.05 + 0.05) / 3)
    assert gan["n_better"] == 3 and gan["n_pairs"] == 3
    trad = paired[(paired["condition"] == "real_traditional_aug") & (paired["metric"] == "test_f1")].iloc[0]
    assert trad["n_better"] == 0
    report = markdown_report(summary, paired)
    assert report.count(VARIANCE_CAVEAT) >= 2 and "±" in report


def test_analysis_rejects_unmatched_counts():
    res = _results()
    res.loc[res["condition"] == "real_gan", "n_added_label_1"] = 9
    with pytest.raises(CountMismatchError):
        check_count_matching(res)


# ----------------------------------------------------------------------------------------------
# slice-position shortcut (dataset report §5)
# ----------------------------------------------------------------------------------------------

def test_relative_position():
    real = pd.DataFrame({"image_id": list("abcdefg"), "patient_id": ["p"] * 5 + ["q", "r"],
                         "slice_num": [3, 4, 5, 6, 7, 10, 2]})
    pos = relative_position(real)
    assert pos[list("abcde")].tolist() == pytest.approx([0, 0.25, 0.5, 0.75, 1])
    assert pos["f"] == 0.5 and pos["g"] == 0.5  # single-slice patients sit in the middle


def test_band_auroc_only_uses_mid_stack_slices():
    pos = pd.Series([0.0, 0.4, 0.5, 0.6, 1.0], index=list("abcde"))
    preds = pd.DataFrame({"image_id": list("abcde"), "label": [0, 0, 1, 1, 0],
                          "prob_tumor": [0.9, 0.2, 0.3, 0.8, 0.9]})
    auc, n = band_auroc(preds, pos, 0.3, 0.7)  # b, c, d: positives (0.3, 0.8) vs negative (0.2)
    assert n == 3 and auc == pytest.approx(1.0)
    auc, n = band_auroc(preds, pos, 0.45, 0.55)  # only one slice, one class
    assert n == 1 and math.isnan(auc)


def test_position_baseline_learns_position_only(world):
    cfg, root, real = world
    real = real.copy()
    real["slice_num"] = real.groupby("patient_id").cumcount() + 1
    real["label"] = (real["slice_num"] == 2).astype(int)  # "tumor" exactly in the middle of each stack
    base = position_baseline(cfg, real)
    assert base["real_fraction"].tolist() == [0.25, 1.0]
    assert (base["test_auroc"] == 1.0).all()  # the shortcut is perfectly learnable
    assert position_baseline(cfg, real.drop(columns="slice_num")).empty


# ----------------------------------------------------------------------------------------------
# Grad-CAM
# ----------------------------------------------------------------------------------------------

def test_gradcam_shape_and_range(cfg):
    torch.manual_seed(0)
    model = build_classifier(cfg)
    x = torch.rand(2, 1, 64, 64) * 2 - 1
    with GradCAM(model, model.layer4) as cam:
        single = cam(x[0])
        batch = cam(x, target=1)
    assert single.shape == (64, 64) and batch.shape == (2, 64, 64)
    for m in (single, batch):
        assert m.min() >= 0 and m.max() <= 1
    assert model.training  # mode restored
    rgb = overlay(x[0], single)
    assert rgb.shape == (64, 64, 3) and rgb.min() >= 0 and rgb.max() <= 1


def test_select_examples():
    preds = pd.DataFrame({"image_id": list("abcde"), "label": [1, 1, 0, 0, 1],
                          "prob_tumor": [0.9, 0.6, 0.8, 0.1, 0.2], "pred": [1, 1, 1, 0, 0],
                          "correct": [True, True, False, True, False]})
    ex = select_examples(preds, 2)
    assert ex[ex["kind"] == "correct"]["image_id"].tolist() == ["a", "d"]  # most confident first
    assert ex[ex["kind"] == "incorrect"]["image_id"].tolist() == ["c", "e"]


# ----------------------------------------------------------------------------------------------
# one-epoch smoke run of the whole grid on dummy data
# ----------------------------------------------------------------------------------------------

def test_grid_smoke_run_resume_and_outputs(world_with_generators):
    cfg, root, real = world_with_generators
    results = run_experiments(cfg, root=root)
    n_expected = len(FRACTIONS) * len(cfg["experiments"]["conditions"]) * len(cfg["experiments"]["seeds"])
    assert len(results) == n_expected
    check_count_matching(results)
    assert results["classifier_run_id"].str.startswith("classifier_").all()
    gan_rows = results[results["condition"].str.startswith("real_gan")]
    assert gan_rows["generation_run_id"].str.startswith("gan_").all()
    filt = results[results["condition"] == "real_gan_filtered"]
    assert filt["autoencoder_run_id"].str.startswith("quality_").all()
    assert results[results["condition"] == "real_only"]["generation_run_id"].isna().all()
    assert "test_band_auroc" in results.columns and (results["n_test_band"] > 0).all()
    for _, r in results.iterrows():  # traceable: every row -> its classifier run with best.pt and predictions
        run_dir = Path(cfg["paths"]["runs_dir"]) / "classifier" / r["classifier_run_id"]
        assert (run_dir / "checkpoints" / "best.pt").is_file()
        preds = pd.read_csv(run_dir / "test_predictions.csv")
        assert len(preds) == (real["split"] == "test").sum()
        assert 0 <= r["test_f1"] <= 1 and r["best_epoch"] == 1
    out = results_path(cfg, root).parent
    for name in ("summary.csv", "paired_differences.csv", "results_table.md", "figures/metrics_vs_fraction.png",
                 "gradcam/index.csv", "position_baseline.csv"):
        assert (out / name).is_file(), name
    assert list((out / "gradcam").glob("*.png"))

    # resume: nothing is retrained
    again = run_experiments(cfg, root=root, analysis=False, gradcam=False)
    assert len(again) == n_expected
    assert len(load_results(results_path(cfg, root))) == n_expected


def test_grid_stops_before_training_if_enabled_manifest_missing(world):
    cfg, root, real = world
    _fake_generator(cfg, root, real, 1.0, write_quality_run_id=True)  # 0.25 generator missing
    with pytest.raises(MissingManifestError, match=r"real_fraction=0\.25"):
        run_experiments(cfg, root=root)
    assert not results_path(cfg, root).exists()  # pre-flight failed before any training
    # real_only alone works without any generator
    cfg["experiments"]["conditions"] = ["real_only"]
    cfg["experiments"]["real_fractions"] = [0.25]
    assert len(run_experiments(cfg, root=root, gradcam=False)) == 1


# ----------------------------------------------------------------------------------------------
# dashboard
# ----------------------------------------------------------------------------------------------

def test_dashboard_runs_with_and_without_results(world_with_generators, monkeypatch):
    from streamlit.testing.v1 import AppTest

    cfg, root, real = world_with_generators
    monkeypatch.setenv("NEUROGEN_PROFILE", "smoke")
    monkeypatch.setenv("NEUROGEN_ROOT", str(root))
    pages = ("Dataset summary", "Real vs synthetic samples", "Quality scores", "Results", "Grad-CAM gallery")

    def check_all_pages():
        at = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=60).run()
        assert not at.exception, at.exception
        for page in pages:
            at.sidebar.radio[0].set_value(page).run()
            assert not at.exception, (page, at.exception)
        return at

    check_all_pages()  # no results yet: every page must cope
    cfg["experiments"]["real_fractions"] = [1.0]
    run_experiments(cfg, root=root)
    at = check_all_pages()
    at.sidebar.radio[0].set_value("Results").run()
    assert any("real_only" in str(df.value) for df in at.dataframe)
    at.sidebar.radio[0].set_value("Grad-CAM gallery").run()
    assert not any("No Grad-CAM" in str(i.value) for i in at.info)
    assert any("Which runs" in str(e.label) for e in at.expander)
