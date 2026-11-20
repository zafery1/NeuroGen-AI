import numpy as np

from neurogen.common.dummy_data import make_dummy_dataset
from neurogen.common.image_io import load_grayscale
from neurogen.common.manifest import read_manifest


def test_creates_valid_manifest_and_images(tmp_path):
    df = make_dummy_dataset(tmp_path, image_size=64, n_patients=10, images_per_patient=2)
    assert len(df) == 20 and set(df["label"]) == {0, 1}
    on_disk = read_manifest(tmp_path / "real.csv", root=tmp_path, check_files=True)
    assert on_disk["image_id"].tolist() == df["image_id"].tolist()
    img = load_grayscale(tmp_path / df.iloc[0]["image_path"])
    assert img.shape == (64, 64) and img.dtype == np.uint8


def test_deterministic(tmp_path):
    a = make_dummy_dataset(tmp_path / "a", n_patients=6, seed=3)
    b = make_dummy_dataset(tmp_path / "b", n_patients=6, seed=3)
    assert a.equals(b)
    pa, pb = (tmp_path / x / a.iloc[0]["image_path"] for x in ("a", "b"))
    assert np.array_equal(load_grayscale(pa), load_grayscale(pb))
