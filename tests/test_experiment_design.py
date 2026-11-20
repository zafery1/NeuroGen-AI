import pandas as pd
import pytest

from neurogen.common.config import load_config, manifest_path
from neurogen.common.dummy_data import make_smoke_dataset
from neurogen.common.experiment_design import (
    InsufficientImagesError,
    MissingManifestError,
    active_conditions,
    active_fractions,
    added_image_counts,
    experiment_grid,
    load_condition_pool,
    required_samples_per_class,
    sample_added_rows,
)
from neurogen.common.manifest import write_manifest
from neurogen.common.splits import subsample_train_patients
from tests.helpers import synthetic_row


@pytest.mark.parametrize(
    "overrides, n_runs",
    [
        ([], 24),  # lean core: 2 fractions x 4 conditions x 3 seeds
        (["diffusion.enabled=true"], 36),  # + 2 diffusion conditions
        (["experiments.enable_optional_fractions=true"], 48),  # 4 fractions
        (["diffusion.enabled=true", "experiments.enable_optional_fractions=true"], 72),
    ],
)
def test_grid_size(overrides, n_runs):
    assert len(experiment_grid(load_config(overrides=overrides))) == n_runs


def test_default_grid_contents():
    cfg = load_config()
    grid = experiment_grid(cfg)
    assert active_fractions(cfg) == [0.25, 1.0]
    assert active_conditions(cfg) == ["real_only", "real_traditional_aug", "real_gan", "real_gan_filtered"]
    assert {r["seed"] for r in grid} == {42, 123, 456}
    assert not any("diffusion" in r["condition"] for r in grid)
    assert len({(r["condition"], r["real_fraction"], r["seed"]) for r in grid}) == len(grid)


def test_smoke_grid_is_small():
    assert len(experiment_grid(load_config(profile="smoke"))) == 8  # 2 x 4 x 1 seed


def test_optional_fractions_merged_sorted():
    cfg = load_config(overrides=["experiments.enable_optional_fractions=true"])
    assert active_fractions(cfg) == [0.1, 0.25, 0.5, 1.0]


def test_unknown_condition_rejected():
    cfg = load_config(overrides=["experiments.conditions=[real_only, real_vae]"])
    with pytest.raises(ValueError, match="real_vae"):
        active_conditions(cfg)


def _pool(n0: int, n1: int, passed_every: int = 1) -> pd.DataFrame:
    rows = [synthetic_row(i, label=int(i >= n0)) for i in range(n0 + n1)]
    for i, r in enumerate(rows):
        r["quality_status"] = "passed" if i % passed_every == 0 else "rejected"
    return pd.DataFrame(rows)


def test_added_counts_follow_real_class_distribution():
    real = pd.DataFrame({"label": [0] * 30 + [1] * 10})
    assert added_image_counts(real, 1.0) == {0: 30, 1: 10}
    assert added_image_counts(real, 0.5) == {0: 15, 1: 5}
    with pytest.raises(ValueError):
        added_image_counts(real, 1.5)


def test_sample_added_rows_exact_deterministic_order_independent():
    pool = _pool(50, 50)
    counts = {0: 12, 1: 7}
    a = sample_added_rows(pool, counts, seed=42)
    assert a["label"].value_counts().to_dict() == {0: 12, 1: 7}
    assert not a["image_id"].duplicated().any()
    assert a.equals(sample_added_rows(pool.sample(frac=1, random_state=0), counts, seed=42))
    assert set(a["image_id"]) != set(sample_added_rows(pool, counts, seed=123)["image_id"])


def test_filtered_and_unfiltered_conditions_get_identical_counts():
    pool = _pool(100, 100, passed_every=2)  # 50% pass rate
    counts = {0: 40, 1: 40}
    unfiltered = sample_added_rows(pool, counts, seed=42)
    filtered = sample_added_rows(pool[pool["quality_status"] == "passed"], counts, seed=42)
    assert unfiltered["label"].value_counts().to_dict() == filtered["label"].value_counts().to_dict()
    assert (filtered["quality_status"] == "passed").all()


def test_insufficient_pool_raises_instead_of_shrinking():
    pool = _pool(100, 100, passed_every=4)  # only 25 passed per class
    with pytest.raises(InsufficientImagesError, match="label 0: need 40"):
        sample_added_rows(pool[pool["quality_status"] == "passed"], {0: 40, 1: 40}, seed=42)


def test_required_samples_per_class():
    real = pd.DataFrame({"label": [0] * 30 + [1] * 10})
    assert required_samples_per_class(real, 1.0, expected_pass_rate=0.5) == 60
    assert required_samples_per_class(real, 0.5, expected_pass_rate=0.75) == 20


def test_smoke_profile_generates_enough_samples(tmp_path):
    cfg = load_config(profile="smoke")
    real = make_smoke_dataset(cfg, root=tmp_path)
    full = subsample_train_patients(real, 1.0, cfg["experiments"]["subset_seed"])
    needed = required_samples_per_class(full, cfg["experiments"]["synthetic_to_real_ratio"], 0.5)
    assert cfg["gan"]["samples_per_class"] >= needed
    assert cfg["diffusion"]["samples_per_class"] >= needed


def _write_synthetic(cfg, root, source: str, fraction: float, statuses: list[str]) -> None:
    rows = [synthetic_row(i, source=source, quality_status=s, label=i % 2) for i, s in enumerate(statuses)]
    write_manifest(pd.DataFrame(rows), manifest_path(cfg, source, fraction=fraction, root=root))


def test_pool_not_needed_for_real_conditions(tmp_path):
    cfg = load_config(profile="smoke")
    assert load_condition_pool(cfg, "real_only", 0.25, root=tmp_path) is None
    assert load_condition_pool(cfg, "real_traditional_aug", 0.25, root=tmp_path) is None


def test_missing_gan_manifest_is_actionable(tmp_path):
    cfg = load_config(profile="smoke")
    with pytest.raises(MissingManifestError) as exc:
        load_condition_pool(cfg, "real_gan", 0.25, root=tmp_path)
    msg = str(exc.value)
    assert "synthetic_gan_f0.25.csv" in msg and "real_fraction=0.25" in msg
    assert "Member 2" in msg and "scripts/sample_gan.py" in msg


def test_missing_diffusion_manifest_mentions_disabling(tmp_path):
    cfg = load_config(profile="smoke", overrides=["diffusion.enabled=true"])
    with pytest.raises(MissingManifestError, match="diffusion.enabled: false"):
        load_condition_pool(cfg, "real_diffusion_filtered", 1.0, root=tmp_path)


def test_unscored_manifest_rejected_for_filtered_condition(tmp_path):
    cfg = load_config(profile="smoke")
    _write_synthetic(cfg, tmp_path, "gan", 1.0, ["pending"] * 4)
    assert len(load_condition_pool(cfg, "real_gan", 1.0, root=tmp_path)) == 4  # unfiltered: fine
    with pytest.raises(MissingManifestError, match="scripts/assess_quality.py"):
        load_condition_pool(cfg, "real_gan_filtered", 1.0, root=tmp_path)


def test_filtered_pool_contains_only_passed(tmp_path):
    cfg = load_config(profile="smoke")
    _write_synthetic(cfg, tmp_path, "gan", 0.25, ["passed", "rejected", "passed", "passed"])
    pool = load_condition_pool(cfg, "real_gan_filtered", 0.25, root=tmp_path)
    assert len(pool) == 3 and (pool["quality_status"] == "passed").all()
