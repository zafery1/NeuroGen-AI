import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from neurogen.common.dataset import ManifestDataset
from neurogen.common.dummy_data import make_dummy_dataset
from neurogen.common.image_io import save_grayscale
from neurogen.common.manifest import ManifestValidationError, combine_manifests
from tests.helpers import synthetic_row


def test_items_follow_tensor_convention(dummy_dataset):
    root, df = dummy_dataset
    ds = ManifestDataset(root / "real.csv", image_size=64, root=root)
    assert len(ds) == len(df)
    image, label = ds[0]
    assert image.shape == (1, 64, 64) and image.dtype == torch.float32
    assert -1.0 <= image.min().item() and image.max().item() <= 1.0
    assert label.dtype == torch.long and label.item() in (0, 1)


def test_split_filter_and_dataloader(dummy_dataset):
    root, df = dummy_dataset
    ds = ManifestDataset(df, image_size=64, root=root, splits=["train"])
    assert len(ds) == (df["split"] == "train").sum()
    assert ds.labels == df.loc[df["split"] == "train", "label"].tolist()
    images, labels = next(iter(DataLoader(ds, batch_size=4)))
    assert images.shape == (4, 1, 64, 64) and labels.shape == (4,)


def test_return_ids_and_transform(dummy_dataset):
    root, df = dummy_dataset
    ds = ManifestDataset(df, image_size=64, root=root, transform=lambda t: t * 0, return_ids=True)
    image, _, image_id = ds[0]
    assert image.abs().sum().item() == 0
    assert image_id == ds.df.iloc[0]["image_id"]


def test_wrong_image_size_raises(dummy_dataset):
    root, df = dummy_dataset
    ds = ManifestDataset(df, image_size=128, root=root)
    with pytest.raises(ValueError, match="expected"):
        ds[0]


def test_128_resolution(tmp_path):
    df = make_dummy_dataset(tmp_path, image_size=128, n_patients=4, images_per_patient=2)
    image, _ = ManifestDataset(df, image_size=128, root=tmp_path)[0]
    assert image.shape == (1, 128, 128)


def test_invalid_dataframe_rejected(dummy_dataset):
    root, df = dummy_dataset
    bad = df.copy()
    bad.loc[0, "label"] = 7
    with pytest.raises(ManifestValidationError):
        ManifestDataset(bad, image_size=64, root=root)


def test_quality_filter_on_combined_manifest(dummy_dataset):
    root, real = dummy_dataset
    synth_rows = [synthetic_row(0, quality_status="passed"), synthetic_row(1, quality_status="rejected")]
    for r in synth_rows:
        save_grayscale(torch.zeros(64, 64, dtype=torch.uint8).numpy(), root / r["image_path"])
    combined = combine_manifests([real, pd.DataFrame(synth_rows)])
    n_real_train = (real["split"] == "train").sum()
    ds = ManifestDataset(combined, image_size=64, root=root, splits=["train"], require_quality_passed=True)
    assert len(ds) == n_real_train + 1
    _ = ds[len(ds) - 1]  # synthetic image loads
