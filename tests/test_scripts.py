"""Smoke tests: every module and script imports, and placeholders fail loudly."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from neurogen.common.config import REPO_ROOT
from neurogen.common.image_io import load_grayscale, save_grayscale

PLACEHOLDER_CALLS = [
    ("neurogen.gan.train", "train_gan"),
    ("neurogen.diffusion.train", "train_diffusion"),
    ("neurogen.quality.train", "train_autoencoder"),
    ("neurogen.quality.filter", "assess_and_filter"),
    ("neurogen.classifier.experiments", "run_experiments"),
    ("neurogen.data.preprocess", "run_preprocessing"),
]


@pytest.mark.parametrize("module, func", PLACEHOLDER_CALLS)
def test_placeholders_raise_not_implemented(module, func, cfg):
    fn = getattr(importlib.import_module(module), func)
    with pytest.raises(NotImplementedError):
        fn(cfg) if func != "assess_and_filter" else fn(cfg, "x.csv")


@pytest.mark.parametrize("script", sorted(p.name for p in (REPO_ROOT / "scripts").glob("*.py")))
def test_scripts_show_help(script):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), "--help"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_check_manifest_script(dummy_dataset):
    root, _ = dummy_dataset
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "check_manifest.py"), str(root / "real.csv"),
           "--root", str(root), "--check-files"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "OK:" in result.stdout

    bad = Path(root / "real.csv").read_text().replace(",val,", ",train,", 1)
    (root / "bad.csv").write_text(bad)
    cmd[2] = str(root / "bad.csv")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 1 and "patient leakage" in result.stderr


def test_check_manifest_duplicates_flag(dummy_dataset):
    root, df = dummy_dataset
    train_path = root / df[df["split"] == "train"].iloc[0]["image_path"]
    save_grayscale(load_grayscale(train_path), root / df[df["split"] == "val"].iloc[0]["image_path"])
    base = [sys.executable, str(REPO_ROOT / "scripts" / "check_manifest.py"), str(root / "real.csv"), "--root", str(root)]
    assert subprocess.run(base, capture_output=True, timeout=120).returncode == 0
    result = subprocess.run(base + ["--check-duplicates"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 1 and "pixel-identical" in result.stderr
