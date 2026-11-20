"""Data-scarcity leakage: synthetic images must come from generators trained only on allowed patients."""

import pandas as pd
import pytest

from neurogen.common.provenance import (
    ProvenanceError,
    assert_run_within_patients,
    assert_synthetic_within_patients,
)
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import RunTracker
from tests.helpers import synthetic_row


def _generation_run(cfg, train_df: pd.DataFrame) -> str:
    """Simulate train run -> checkpoint -> sampling run; return the sampling run_id."""
    train_run = RunTracker(cfg, "gan", name="train", use_tensorboard=False)
    train_run.save_training_data(train_df)
    ckpt = train_run.save_checkpoint({"generator": {}}, epoch=0, step=0, name="best")
    sample_run = RunTracker(cfg, "gan", name="sample", use_tensorboard=False)
    sample_run.inherit_training_data(ckpt)
    return sample_run.run_id


def _synthetic(run_id: str) -> pd.DataFrame:
    return pd.DataFrame([synthetic_row(i, generation_run_id=run_id) for i in range(3)])


def test_generator_trained_on_same_fraction_is_allowed(cfg, dummy_dataset):
    _, real = dummy_dataset
    subset = subsample_train_patients(real, 0.5, seed=1)
    run_id = _generation_run(cfg, subset)
    assert_synthetic_within_patients(_synthetic(run_id), subset["patient_id"], cfg)
    # a generator trained on a smaller nested subset is also fine for a larger fraction
    bigger = subsample_train_patients(real, 1.0, seed=1)
    assert_synthetic_within_patients(_synthetic(run_id), bigger["patient_id"], cfg)


def test_full_data_generator_rejected_for_small_fraction(cfg, dummy_dataset):
    _, real = dummy_dataset
    run_id = _generation_run(cfg, subsample_train_patients(real, 1.0, seed=1))
    small = subsample_train_patients(real, 0.25, seed=1)
    with pytest.raises(ProvenanceError, match="outside the allowed training subset"):
        assert_synthetic_within_patients(_synthetic(run_id), small["patient_id"], cfg)


def test_missing_provenance_fails_closed(cfg):
    with pytest.raises(ProvenanceError, match="No training_data.csv"):
        assert_synthetic_within_patients(_synthetic("gan_unknown_run"), ["patient_0000"], cfg)


def test_save_training_data_rejects_val_test(cfg, dummy_dataset):
    _, real = dummy_dataset
    tracker = RunTracker(cfg, "gan", use_tensorboard=False)
    with pytest.raises(Exception, match="real training images only"):
        tracker.save_training_data(real)  # includes val/test rows


def test_inherit_requires_training_data(cfg):
    train_run = RunTracker(cfg, "gan", use_tensorboard=False)
    ckpt = train_run.save_checkpoint({}, epoch=0, step=0)
    with pytest.raises(ProvenanceError):
        RunTracker(cfg, "gan", use_tensorboard=False).inherit_training_data(ckpt)


def test_real_rows_ignored(cfg, dummy_dataset):
    _, real = dummy_dataset
    assert_synthetic_within_patients(real, [], cfg)  # no synthetic rows -> nothing to check


def test_autoencoder_run_checked_like_generators(cfg, dummy_dataset):
    _, real = dummy_dataset
    full = subsample_train_patients(real, 1.0, seed=1)
    small = subsample_train_patients(real, 0.25, seed=1)
    ae_run = RunTracker(cfg, "quality", name="train_f1", use_tensorboard=False)
    ae_run.save_training_data(full)
    assert_run_within_patients(cfg, "quality", ae_run.run_id, full["patient_id"])
    with pytest.raises(ProvenanceError, match="quality run"):
        assert_run_within_patients(cfg, "quality", ae_run.run_id, small["patient_id"])
