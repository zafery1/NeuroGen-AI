"""Tests for the conditional GAN models (Member 2). CPU only, tiny widths and batches."""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
import torch

from neurogen.common.config import load_config, manifest_path
from neurogen.common.dummy_data import make_smoke_dataset
from neurogen.common.image_io import load_grayscale
from neurogen.common.manifest import ManifestValidationError, read_manifest, validate_manifest
from neurogen.common.provenance import ProvenanceError, assert_synthetic_within_patients
from neurogen.common.seed import set_seed
from neurogen.common.splits import subsample_train_patients
from neurogen.common.tracking import load_checkpoint
from neurogen.gan.augment import diff_augment
from neurogen.gan.models import Discriminator, Generator, num_blocks
from neurogen.gan.sample import generate, sample_to_manifest
from neurogen.gan.train import sample_diversity, train_gan


def _tiny(cfg: dict, image_size: int) -> dict:
    """The test config, shrunk so both networks build and run in milliseconds."""
    cfg = copy.deepcopy(cfg)
    cfg["project"]["image_size"] = image_size
    cfg["gan"].update(latent_dim=8, label_embedding_dim=4, generator_channels=4, discriminator_channels=4)
    return cfg


@pytest.mark.parametrize(("size", "blocks"), [(64, 4), (128, 5)])
def test_num_blocks_from_image_size(size: int, blocks: int) -> None:
    assert num_blocks(size) == blocks


@pytest.mark.parametrize("size", [0, 4, 100])
def test_num_blocks_rejects_bad_sizes(size: int) -> None:
    with pytest.raises(ValueError):
        num_blocks(size)


@pytest.mark.parametrize("size", [64, 128])
def test_generator_shape_and_range(cfg: dict, size: int) -> None:
    cfg = _tiny(cfg, size)
    torch.manual_seed(0)
    g = Generator(cfg)
    z = torch.randn(3, cfg["gan"]["latent_dim"])
    out = g(z, torch.tensor([0, 1, 0]))
    assert out.shape == (3, 1, size, size)
    assert out.dtype == torch.float32
    assert out.min() >= -1.0 and out.max() <= 1.0


@pytest.mark.parametrize("size", [64, 128])
def test_discriminator_returns_one_logit_per_image(cfg: dict, size: int) -> None:
    cfg = _tiny(cfg, size)
    d = Discriminator(cfg)
    out = d(torch.rand(3, 1, size, size) * 2 - 1, torch.tensor([0, 1, 1]))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_generator_output_depends_on_label(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    torch.manual_seed(0)
    g = Generator(cfg).eval()
    z = torch.randn(1, cfg["gan"]["latent_dim"]).repeat(2, 1)  # same noise, different labels
    with torch.no_grad():
        out = g(z, torch.tensor([0, 1]))
    assert not torch.allclose(out[0], out[1])


def test_discriminator_output_depends_on_label(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    torch.manual_seed(0)
    d = Discriminator(cfg).eval()
    x = (torch.rand(1, 1, 64, 64) * 2 - 1).repeat(2, 1, 1, 1)  # same image, different labels
    with torch.no_grad():
        out = d(x, torch.tensor([0, 1]))
    assert not torch.isclose(out[0], out[1])


def test_one_backward_step_reaches_every_parameter(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    g, d = Generator(cfg), Discriminator(cfg)
    labels = torch.tensor([0, 1, 0, 1])
    fake = g(torch.randn(4, cfg["gan"]["latent_dim"]), labels)
    d(fake, labels).mean().backward()
    for name, p in [*g.named_parameters(), *d.named_parameters()]:
        assert p.grad is not None, f"no gradient for {name}"


# --- DiffAugment --------------------------------------------------------------------------


def test_diff_augment_keeps_shape_and_range_and_is_differentiable() -> None:
    x = (torch.rand(6, 1, 64, 64) * 2 - 1).requires_grad_()
    out = diff_augment(x)
    assert out.shape == x.shape
    assert out.min() >= -1 and out.max() <= 1
    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0  # G still gets gradients through it


def test_diff_augment_changes_images_reproducibly() -> None:
    x = torch.rand(4, 1, 32, 32) * 2 - 1
    torch.manual_seed(0)
    a = diff_augment(x)
    torch.manual_seed(0)
    b = diff_augment(x)
    assert torch.equal(a, b)
    assert not torch.allclose(a, x)


def test_diff_augment_fills_with_black_background() -> None:
    torch.manual_seed(0)
    out = diff_augment(torch.ones(8, 1, 32, 32))  # an all-white image
    assert (out == -1).any()  # shifted-in borders and the cutout are background, not grey


# --- training -----------------------------------------------------------------------------


def test_sample_diversity_detects_identical_images() -> None:
    labels = torch.tensor([0, 0, 1, 1])
    same = torch.zeros(4, 1, 8, 8)
    varied = torch.rand(4, 1, 8, 8) * 2 - 1
    assert sample_diversity(same, labels) == {"diversity_non_tumor": 0.0, "diversity_tumor": 0.0}
    assert all(v > 0.1 for v in sample_diversity(varied, labels).values())


@pytest.fixture
def smoke_cfg(tmp_path: Path) -> dict:
    """Smoke profile with tiny networks, runs in tmp_path, dummy real.csv written there."""
    cfg = load_config(profile="smoke")
    cfg["paths"]["runs_dir"] = str(tmp_path / "runs")
    cfg["gan"].update(latent_dim=8, label_embedding_dim=4, generator_channels=4, discriminator_channels=4,
                      epochs=2, batch_size=8)
    make_smoke_dataset(cfg, root=tmp_path, n_patients=10, images_per_patient=3)
    return cfg


def _run_dir(cfg: dict, run_id: str) -> Path:
    return Path(cfg["paths"]["runs_dir"]) / "gan" / run_id


def test_train_gan_writes_a_complete_run(smoke_cfg: dict, tmp_path: Path) -> None:
    set_seed(0)
    run_id = train_gan(smoke_cfg, root=tmp_path)
    run_dir = _run_dir(smoke_cfg, run_id)

    assert run_id.endswith("_train_f1")  # naming the smoke runner relies on
    for name in ("last.pt", "best.pt"):
        ckpt = load_checkpoint(run_dir / "checkpoints" / name)
        assert set(ckpt["model_state"]) == {"generator", "discriminator"}
        assert set(ckpt["optimizer_state"]) == {"generator", "discriminator"}
        assert ckpt["epoch"] == 2

    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert {"loss_d", "loss_g", "d_real_mean", "d_fake_mean"} <= set(metrics["name"])
    assert {"diversity_non_tumor", "diversity_tumor"} <= set(metrics["name"])
    assert sorted(metrics["step"].unique()) == [1, 2]
    assert len(list((run_dir / "samples").glob("*.png"))) == 2


def test_train_gan_records_only_the_fraction_of_real_train_patients(smoke_cfg: dict, tmp_path: Path) -> None:
    real = read_manifest(manifest_path(smoke_cfg, "real", root=tmp_path))
    smoke_cfg["gan"].update(real_fraction=0.5, epochs=1)
    run_id = train_gan(smoke_cfg, root=tmp_path)

    used = read_manifest(_run_dir(smoke_cfg, run_id) / "training_data.csv")
    train_patients = set(real.loc[real["split"] == "train", "patient_id"])
    assert set(used["split"]) == {"train"} and set(used["source"]) == {"real"}
    assert set(used["patient_id"]) < train_patients  # a strict subset at 0.5


def test_train_gan_refuses_validation_images(smoke_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    """If patient selection ever let val rows through, the provenance guard must stop training."""
    import neurogen.gan.train as gan_train

    def leaky_subset(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
        return df[df["split"].isin(["train", "val"])].reset_index(drop=True)

    monkeypatch.setattr(gan_train, "subsample_train_patients", leaky_subset)
    with pytest.raises(ManifestValidationError, match="val"):
        train_gan(smoke_cfg, root=tmp_path)


def test_train_gan_is_reproducible(smoke_cfg: dict, tmp_path: Path) -> None:
    smoke_cfg["gan"]["epochs"] = 1
    states = []
    for _ in range(2):
        set_seed(0)
        run_id = train_gan(smoke_cfg, root=tmp_path)
        states.append(load_checkpoint(_run_dir(smoke_cfg, run_id) / "checkpoints" / "best.pt")["model_state"])
    for name, tensor in states[0]["generator"].items():
        assert torch.equal(tensor, states[1]["generator"][name]), name


# --- sampling -----------------------------------------------------------------------------


def test_generate_is_deterministic_for_a_seed(cfg: dict) -> None:
    cfg = _tiny(cfg, 64)
    torch.manual_seed(0)
    g = Generator(cfg)
    labels = torch.tensor([0, 1, 1])
    device = torch.device("cpu")
    a, b = generate(g, labels, device, seed=7), generate(g, labels, device, seed=7)
    assert a.shape == (3, 1, 64, 64) and a.dtype == torch.float32
    assert a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b)
    assert not torch.equal(a, generate(g, labels, device, seed=8))


@pytest.fixture
def trained(smoke_cfg: dict, tmp_path: Path) -> tuple[dict, Path]:
    """A 1-epoch tiny GAN at fraction 0.5 and its best.pt."""
    smoke_cfg["gan"].update(real_fraction=0.5, epochs=1, samples_per_class=5)
    set_seed(0)
    run_id = train_gan(smoke_cfg, root=tmp_path)
    return smoke_cfg, _run_dir(smoke_cfg, run_id) / "checkpoints" / "best.pt"


def test_sample_to_manifest_writes_a_valid_manifest(trained, tmp_path: Path) -> None:
    cfg, ckpt = trained
    run_id = sample_to_manifest(cfg, ckpt, root=tmp_path)
    manifest = read_manifest(manifest_path(cfg, "gan", fraction=0.5, root=tmp_path))

    validate_manifest(manifest, root=tmp_path, check_files=True)
    assert manifest_path(cfg, "gan", fraction=0.5, root=tmp_path).name == "synthetic_gan_f0.5.csv"
    assert manifest["label"].value_counts().to_dict() == {0: 5, 1: 5}
    assert set(manifest["source"]) == {"gan"} and set(manifest["split"]) == {"train"}
    assert set(manifest["quality_status"]) == {"pending"}
    assert set(manifest["generation_run_id"]) == {run_id}
    assert (manifest["patient_id"].fillna("") == "").all()
    assert all(f"/gan/{run_id}/" in p for p in manifest["image_path"])
    assert load_grayscale(tmp_path / manifest["image_path"].iloc[0]).shape == (64, 64)


def test_sampling_inherits_provenance(trained, tmp_path: Path) -> None:
    cfg, ckpt = trained
    sample_to_manifest(cfg, ckpt, root=tmp_path)
    synthetic = read_manifest(manifest_path(cfg, "gan", fraction=0.5, root=tmp_path))
    real = read_manifest(manifest_path(cfg, "real", root=tmp_path))
    seed = cfg["experiments"]["subset_seed"]

    for fraction in (0.5, 1.0):  # classifier subsets the generator is allowed for
        allowed = subsample_train_patients(real, fraction, seed)["patient_id"]
        assert_synthetic_within_patients(synthetic, allowed, cfg)
    smaller = subsample_train_patients(real, 0.25, seed)["patient_id"]
    with pytest.raises(ProvenanceError):
        assert_synthetic_within_patients(synthetic, smaller, cfg)


def test_sampling_is_reproducible(trained, tmp_path: Path) -> None:
    cfg, ckpt = trained
    pixels = []
    for _ in range(2):
        sample_to_manifest(cfg, ckpt, root=tmp_path)
        manifest = read_manifest(manifest_path(cfg, "gan", fraction=0.5, root=tmp_path))
        pixels.append([load_grayscale(tmp_path / p).tobytes() for p in manifest["image_path"]])
    assert pixels[0] == pixels[1]


def test_sampling_refuses_a_checkpoint_from_another_fraction(trained, tmp_path: Path) -> None:
    cfg, ckpt = trained
    cfg["gan"]["real_fraction"] = 1.0
    with pytest.raises(ValueError, match="real_fraction"):
        sample_to_manifest(cfg, ckpt, root=tmp_path)
