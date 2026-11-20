import pandas as pd
import pytest

from neurogen.common.image_io import load_grayscale, save_grayscale
from neurogen.common.manifest import (
    MANIFEST_COLUMNS,
    ManifestValidationError,
    assert_generative_training_set,
    assert_no_cross_split_duplicates,
    find_cross_split_duplicates,
    combine_manifests,
    empty_manifest,
    read_manifest,
    select_rows,
    validate_manifest,
    write_manifest,
)
from tests.helpers import make_row, synthetic_row


def _df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(MANIFEST_COLUMNS))


def _assert_invalid(df: pd.DataFrame, fragment: str) -> None:
    with pytest.raises(ManifestValidationError, match=fragment):
        validate_manifest(df)


def test_valid_manifest_passes(dummy_dataset):
    root, df = dummy_dataset
    validate_manifest(df, root=root, check_files=True)


def test_empty_manifest_is_valid():
    validate_manifest(empty_manifest())


def test_missing_column():
    _assert_invalid(_df(make_row()).drop(columns=["quality_status"]), "missing columns")


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"label": 2}, "label"),
        ({"source": "vae"}, "source"),
        ({"split": "holdout"}, "split"),
        ({"quality_status": "ok"}, "quality_status"),
        ({"image_path": ""}, "image_path: 1 empty"),
        ({"patient_id": ""}, "patient_id: required"),
        ({"generation_run_id": "gan_x"}, "generation_run_id: must be empty"),
        ({"quality_status": "passed"}, "must be 'not_applicable'"),
    ],
)
def test_invalid_real_rows(overrides, fragment):
    _assert_invalid(_df(make_row(**overrides)), fragment)


def test_duplicate_ids_and_paths():
    _assert_invalid(_df(make_row(), make_row(image_path="other.png")), "image_id: 1 duplicate")
    _assert_invalid(_df(make_row(), make_row(image_id="real_2")), "image_path: 1 duplicate")


def test_patient_leakage_detected():
    df = _df(make_row(), make_row(image_id="real_2", image_path="b.png", split="test"))
    _assert_invalid(df, "patient leakage")


@pytest.mark.parametrize("split", ["val", "test"])
def test_synthetic_only_in_train(split):
    _assert_invalid(_df(synthetic_row(split=split)), "may only be in 'train'")


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"generation_run_id": ""}, "generation_run_id: required"),
        ({"patient_id": "p1"}, "patient_id: must be empty"),
        ({"quality_status": "not_applicable"}, "pending, passed or rejected"),
    ],
)
def test_invalid_synthetic_rows(overrides, fragment):
    _assert_invalid(_df(synthetic_row(**overrides)), fragment)


def test_traditional_aug_must_come_from_train_patients():
    test_patient = make_row(image_id="real_t", image_path="t.png", patient_id="p_test", split="test")
    aug = make_row(image_id="aug_1", image_path="aug1.png", source="traditional_aug", patient_id="p_test")
    _assert_invalid(_df(make_row(), test_patient, aug), "non-training patients")
    ok_aug = make_row(image_id="aug_2", image_path="aug2.png", source="traditional_aug", patient_id="p1")
    validate_manifest(_df(make_row(), test_patient, ok_aug))


def test_all_errors_reported_together():
    with pytest.raises(ManifestValidationError) as exc:
        validate_manifest(_df(make_row(label=5, split="nope")))
    assert "label" in str(exc.value) and "split" in str(exc.value)


def test_check_files_detects_missing(tmp_path):
    with pytest.raises(ManifestValidationError, match="not found"):
        validate_manifest(_df(make_row()), root=tmp_path, check_files=True)


def test_roundtrip_preserves_empty_strings_and_extra_columns(tmp_path):
    df = _df(make_row(), synthetic_row())
    df["recon_error"] = [0.1, 0.2]
    path = write_manifest(df, tmp_path / "m" / "manifest.csv")
    back = read_manifest(path)
    assert list(back.columns[: len(MANIFEST_COLUMNS)]) == list(MANIFEST_COLUMNS)
    assert back.loc[0, "generation_run_id"] == "" and back.loc[1, "patient_id"] == ""
    assert back["label"].dtype.kind == "i"
    assert back["recon_error"].tolist() == [0.1, 0.2]


def test_write_refuses_invalid(tmp_path):
    with pytest.raises(ManifestValidationError):
        write_manifest(_df(make_row(label=3)), tmp_path / "bad.csv")
    assert not (tmp_path / "bad.csv").exists()


def test_combine_detects_cross_manifest_duplicates(dummy_dataset):
    _, real = dummy_dataset
    synth = _df(synthetic_row(0), synthetic_row(1))
    assert len(combine_manifests([real, synth])) == len(real) + 2
    with pytest.raises(ManifestValidationError):
        combine_manifests([real, real])


def test_select_rows():
    df = _df(
        make_row(),
        synthetic_row(0, quality_status="passed"),
        synthetic_row(1, quality_status="rejected"),
        synthetic_row(2, quality_status="pending"),
    )
    assert len(select_rows(df, splits=["train"])) == 4
    assert len(select_rows(df, sources=["real"])) == 1
    kept = select_rows(df, require_quality_passed=True)
    assert set(kept["image_id"]) == {"real_0001", "gan_run1_000000"}


def test_generative_training_guard(dummy_dataset):
    _, df = dummy_dataset
    assert_generative_training_set(select_rows(df, splits=["train"], sources=["real"]))
    with pytest.raises(ManifestValidationError, match="real training images only"):
        assert_generative_training_set(df)  # contains val/test
    with pytest.raises(ManifestValidationError, match="real training images only"):
        assert_generative_training_set(_df(synthetic_row()))
    with pytest.raises(ManifestValidationError, match="empty"):
        assert_generative_training_set(empty_manifest())


@pytest.mark.parametrize("bad_path", ["/abs/img.png", "../outside.png", "a/../../b.png", "C:\\data\\x.png", "..\\x.png"])
def test_unsafe_image_paths_rejected(bad_path):
    _assert_invalid(_df(make_row(image_path=bad_path)), "absolute or contain")


def test_patient_id_whitespace_rejected():
    _assert_invalid(_df(make_row(patient_id=" p1")), "whitespace")


def test_cross_split_pixel_duplicates(dummy_dataset):
    root, df = dummy_dataset
    assert find_cross_split_duplicates(df, root).empty
    assert_no_cross_split_duplicates(df, root)

    # Copy a train image's pixels over a test image -> same pixels in two splits.
    train_path = root / df[df["split"] == "train"].iloc[0]["image_path"]
    test_row = df[df["split"] == "test"].iloc[0]
    save_grayscale(load_grayscale(train_path), root / test_row["image_path"])
    dups = find_cross_split_duplicates(df, root)
    assert set(dups["split"]) == {"train", "test"} and test_row["image_id"] in set(dups["image_id"])
    with pytest.raises(ManifestValidationError, match="pixel-identical"):
        assert_no_cross_split_duplicates(df, root)


def test_synthetic_copy_of_test_image_detected(dummy_dataset):
    root, df = dummy_dataset
    test_row = df[df["split"] == "test"].iloc[0]
    synth = synthetic_row(0)
    save_grayscale(load_grayscale(root / test_row["image_path"]), root / synth["image_path"])
    combined = combine_manifests([df, _df(synth)])
    with pytest.raises(ManifestValidationError, match="pixel-identical"):
        assert_no_cross_split_duplicates(combined, root)
