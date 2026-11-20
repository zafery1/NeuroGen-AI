"""Guard against committing data, checkpoints, secrets or environments, and against untracked code.

Uses `git ls-files --cached --others --exclude-standard`, i.e. every file git
would include in a commit. Skipped when git or the repository is unavailable.
"""

import shutil
import subprocess

import pytest

from neurogen.common.config import REPO_ROOT

FORBIDDEN_PREFIXES = ("data/", ".venv/", "venv/", "outputs/", "results/", "runs/", "checkpoints/")
FORBIDDEN_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".nii", ".nii.gz", ".dcm", ".npz", ".npy", ".h5")
FORBIDDEN_NAMES = (".env", "kaggle.json", "credentials.json", "settings.local.json", "id_rsa")
REQUIRED = (
    "neurogen/common/manifest.py",
    "neurogen/data/__init__.py",
    "neurogen/gan/__init__.py",
    "neurogen/diffusion/__init__.py",
    "neurogen/quality/__init__.py",
    "neurogen/classifier/__init__.py",
    "scripts/check_manifest.py",
    "scripts/run_smoke_test.py",
    "neurogen/common/experiment_design.py",
    "app/dashboard.py",
    "docs/data_contracts.md",
    "tests/conftest.py",
    "config.yaml",
    "requirements.txt",
    "pyproject.toml",
    ".github/workflows/tests.yml",
    "data/.gitkeep",
)


@pytest.fixture(scope="module")
def candidate_files() -> list[str]:
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    return out.stdout.splitlines()


def test_nothing_forbidden_would_be_committed(candidate_files):
    bad = [
        f for f in candidate_files
        if (f.startswith(FORBIDDEN_PREFIXES) and f != "data/.gitkeep")
        or f.endswith(FORBIDDEN_SUFFIXES)
        or f.rsplit("/", 1)[-1] in FORBIDDEN_NAMES
        or "__pycache__" in f
    ]
    assert not bad, f"These files would be committed but must not be: {bad}"


def test_required_files_are_tracked(candidate_files):
    missing = [f for f in REQUIRED if f not in candidate_files]
    assert not missing, f"Not tracked (check .gitignore): {missing}"
