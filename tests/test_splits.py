import pandas as pd
import pytest

from neurogen.common.manifest import MANIFEST_COLUMNS, validate_manifest
from neurogen.common.splits import (
    _allocate,
    fill_missing_patient_ids,
    patient_level_split,
    split_summary,
    subsample_train_patients,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _unsplit(n_patients: int = 40, per_patient: int = 4, missing_ids: bool = False) -> pd.DataFrame:
    rows = []
    for p in range(n_patients):
        for i in range(per_patient):
            rows.append(
                {
                    "image_id": f"real_{p}_{i}",
                    "image_path": f"img/{p}_{i}.png",
                    "label": int(p % 3 == 0),
                    "source": "real",
                    "split": "",
                    "patient_id": "" if missing_ids else f"p{p}",
                    "generation_run_id": "",
                    "quality_status": "not_applicable",
                }
            )
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))


def test_no_patient_in_two_splits_and_manifest_valid():
    out = patient_level_split(_unsplit(), RATIOS, seed=0)
    assert (out.groupby("patient_id")["split"].nunique() == 1).all()
    validate_manifest(out)


def test_reproducible_and_order_independent():
    df = _unsplit()
    a = patient_level_split(df, RATIOS, seed=42).set_index("image_id")["split"]
    b = patient_level_split(df.sample(frac=1, random_state=1), RATIOS, seed=42).set_index("image_id")["split"]
    assert a.sort_index().equals(b.sort_index())


def test_different_seed_changes_assignment():
    df = _unsplit()
    a = patient_level_split(df, RATIOS, seed=1)["split"]
    b = patient_level_split(df, RATIOS, seed=2)["split"]
    assert not a.equals(b)


def test_ratios_and_stratification():
    out = patient_level_split(_unsplit(n_patients=100), RATIOS, seed=0)
    patients = out.groupby("split")["patient_id"].nunique()
    assert patients["train"] == pytest.approx(70, abs=2)
    assert patients["val"] == pytest.approx(15, abs=2)
    assert patients["test"] == pytest.approx(15, abs=2)
    # every split contains both classes
    assert (out.groupby("split")["label"].nunique() == 2).all()


def test_missing_patient_ids_rejected_then_filled(caplog):
    df = _unsplit(n_patients=5, missing_ids=True)
    with pytest.raises(ValueError, match="fill_missing_patient_ids"):
        patient_level_split(df, RATIOS, seed=0)
    filled, n = fill_missing_patient_ids(df)
    assert n == len(df)
    assert filled["patient_id"].str.startswith("img_").all()
    assert "leakage cannot be ruled out" in caplog.text
    patient_level_split(filled, RATIOS, seed=0)


def test_bad_ratios():
    with pytest.raises(ValueError):
        patient_level_split(_unsplit(), {"train": 0.5, "val": 0.1, "test": 0.1}, seed=0)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 13])
def test_allocate_sums_to_n(n):
    counts = _allocate(n, RATIOS)
    assert sum(counts.values()) == n and min(counts.values()) >= 0


def test_split_summary(dummy_dataset):
    _, df = dummy_dataset
    summary = split_summary(df)
    assert list(summary.index) == ["train", "val", "test"]
    assert summary["images_total"].sum() == len(df)
    assert summary["patients"].sum() == df["patient_id"].nunique()


def test_split_rejects_non_real_rows():
    df = _unsplit(n_patients=3)
    df.loc[0, "source"] = "gan"
    with pytest.raises(ValueError, match="only accepts real"):
        patient_level_split(df, RATIOS, seed=0)


def test_subsample_is_nested_train_only_and_stratified():
    df = patient_level_split(_unsplit(n_patients=100), RATIOS, seed=0)
    subsets = {f: set(subsample_train_patients(df, f, seed=1234)["patient_id"]) for f in (0.1, 0.25, 0.5, 1.0)}
    assert subsets[0.1] < subsets[0.25] < subsets[0.5] < subsets[1.0]
    assert subsets[1.0] == set(df.loc[df["split"] == "train", "patient_id"])
    small = subsample_train_patients(df, 0.1, seed=1234)
    assert (small["split"] == "train").all() and (small["source"] == "real").all()
    assert set(small["label"]) == {0, 1}
    # all images of a selected patient are kept
    assert len(small) == 4 * small["patient_id"].nunique()


def test_subsample_reproducible_and_seed_dependent():
    df = patient_level_split(_unsplit(n_patients=100), RATIOS, seed=0)
    a = subsample_train_patients(df, 0.25, seed=1)
    assert a.equals(subsample_train_patients(df.sample(frac=1, random_state=3), 0.25, seed=1))
    assert set(a["patient_id"]) != set(subsample_train_patients(df, 0.25, seed=2)["patient_id"])


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_subsample_rejects_bad_fraction(fraction):
    df = patient_level_split(_unsplit(n_patients=10), RATIOS, seed=0)
    with pytest.raises(ValueError):
        subsample_train_patients(df, fraction, seed=0)
