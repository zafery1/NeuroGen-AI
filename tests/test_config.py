from pathlib import Path

import pytest
import yaml

from neurogen.common.config import (
    REPO_ROOT,
    ConfigError,
    load_config,
    manifest_path,
    resolve_path,
)


def _write(tmp_path: Path, cfg: dict) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_default_config_loads_and_is_valid():
    cfg = load_config()
    assert cfg["project"]["image_size"] in (64, 128)
    assert cfg["classifier"]["pretrained"] is False
    assert cfg["diffusion"]["enabled"] is False  # stretch goal off by default


@pytest.mark.parametrize("size", [64, 128])
def test_image_size_substituted_into_paths(size):
    cfg = load_config(overrides=[f"project.image_size={size}"])
    assert cfg["paths"]["processed_dir"] == f"data/processed/{size}"
    assert cfg["paths"]["manifest_dir"] == f"data/manifests/{size}"
    assert "{" not in "".join(cfg["paths"].values())


def test_overrides_are_parsed_as_yaml_types():
    cfg = load_config(overrides=["gan.lr_generator=0.001", "gan.betas=[0.0, 0.9]", "project.deterministic=true"])
    assert cfg["gan"]["lr_generator"] == pytest.approx(0.001)
    assert cfg["gan"]["betas"] == [0.0, 0.9]
    assert cfg["project"]["deterministic"] is True


@pytest.mark.parametrize("bad", ["gan.learning_rate=1", "nosection.key=1", "missing_equals"])
def test_unknown_or_malformed_override_rejected(bad):
    with pytest.raises(ConfigError):
        load_config(overrides=[bad])


@pytest.mark.parametrize(
    "override",
    [
        "project.image_size=96",
        "project.device=tpu",
        "classifier.pretrained=true",
        "gan.real_fraction=0",
        "quality.real_fraction=1.5",
        "experiments.real_fractions=[0.0, 1.0]",
        "data.split_ratios={train: 0.8, val: 0.15, test: 0.15}",
    ],
)
def test_invalid_values_rejected(override):
    with pytest.raises(ConfigError):
        load_config(overrides=[override])


def test_missing_section_rejected(tmp_path):
    cfg = load_config()
    del cfg["data"]
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, cfg))


def test_resolve_and_manifest_paths(tmp_path):
    cfg = load_config()
    assert resolve_path(cfg, "raw_dir") == REPO_ROOT / "data/raw"
    assert manifest_path(cfg, "real", root=tmp_path) == tmp_path / "data/manifests/64/real.csv"
    assert manifest_path(cfg, "gan", fraction=0.25).name == "synthetic_gan_f0.25.csv"
    assert manifest_path(cfg, "diffusion", fraction=1).name == "synthetic_diffusion_f1.csv"
    with pytest.raises(ConfigError, match="per data fraction"):
        manifest_path(cfg, "gan")
    cfg["paths"]["raw_dir"] = str(tmp_path)
    assert resolve_path(cfg, "raw_dir") == tmp_path  # absolute paths untouched
