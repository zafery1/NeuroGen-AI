"""Run the condition × real_fraction × seed grid → ``results/{size}/experiments.csv``.

* The grid comes from :func:`neurogen.common.experiment_design.experiment_grid`
  (24 core runs; 36 when ``diffusion.enabled``). It is never hard-coded here.
* **Pre-flight**: before any training, the training set of *every* run is planned. This
  runs all provenance checks and stops with an error if a manifest for an enabled
  condition is missing or unscored, a generator/autoencoder saw too many patients, or a
  filtered pool is too small. Nothing is skipped silently.
* **Resumable**: runs already in ``experiments.csv`` are skipped; each finished run is
  appended immediately.
* After the grid: the analysis tables/figure and the Grad-CAM figures.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from neurogen.classifier.analysis import GRID_KEY, analyze, check_count_matching
from neurogen.classifier.training_set import TrainingSetPlan, plan_training_set
from neurogen.common.config import REPO_ROOT, manifest_path, resolve_path
from neurogen.common.experiment_design import experiment_grid
from neurogen.common.manifest import read_manifest

logger = logging.getLogger(__name__)

RESULTS_FILE = "experiments.csv"
BASELINE_FILE = "position_baseline.csv"
# data_contracts.md §6 first, then extra columns.
RESULT_COLUMNS = [
    "condition", "real_fraction", "seed", "n_real_train", "n_added_label_0", "n_added_label_1",
    "best_epoch", "val_f1", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_auroc",
    "test_band_auroc", "n_test_band",
    "classifier_run_id", "generation_run_id", "autoencoder_run_id",
    "n_real_patients", "epochs_trained", "val_loss",
]


def results_path(cfg: dict[str, Any], root: str | Path = REPO_ROOT) -> Path:
    return resolve_path(cfg, "results_dir", root) / RESULTS_FILE


def _key(condition: str, real_fraction: float, seed: int) -> tuple[str, float, int]:
    return condition, round(float(real_fraction), 6), int(seed)


def load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    return pd.read_csv(path, dtype={"classifier_run_id": str, "generation_run_id": str, "autoencoder_run_id": str},
                       keep_default_na=False, na_values=[""])


def append_result(path: Path, row: dict[str, Any]) -> None:
    """Append one run to the results CSV (header written on first use)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = RESULT_COLUMNS + [c for c in row if c not in RESULT_COLUMNS]
    pd.DataFrame([row]).reindex(columns=cols).to_csv(path, mode="a", header=not path.is_file(), index=False)


def preflight(
    cfg: dict[str, Any], real: pd.DataFrame, grid: list[dict[str, Any]], root: str | Path = REPO_ROOT
) -> dict[tuple, TrainingSetPlan]:
    """Plan every run's training set, failing loudly on any missing input or provenance problem."""
    plans = {}
    for run in grid:
        plans[_key(**run)] = plan_training_set(cfg, real, run["condition"], run["real_fraction"], run["seed"], root)
    # matched counts across augmentation conditions, before spending any compute
    check_count_matching(pd.DataFrame([{**dict(zip(GRID_KEY, k)), **p.summary()} for k, p in plans.items()]))
    return plans


def write_position_baseline(cfg: dict[str, Any], root: str | Path = REPO_ROOT,
                            real: pd.DataFrame | None = None) -> Path:
    """Fit/evaluate the position-only baseline and write ``position_baseline.csv`` next to the results."""
    from neurogen.classifier.shortcut import position_baseline

    if real is None:
        real = read_manifest(manifest_path(cfg, "real", root=root))
    path = results_path(cfg, root).parent / BASELINE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    position_baseline(cfg, real).to_csv(path, index=False)
    return path


def run_experiments(
    cfg: dict[str, Any],
    root: str | Path = REPO_ROOT,
    dry_run: bool = False,
    analysis: bool = True,
    gradcam: bool = True,
) -> pd.DataFrame:
    """Run (or resume) the whole grid; return the results table.

    Args:
        cfg: Config.
        root: Directory the manifests' image paths are relative to.
        dry_run: Only run the pre-flight checks; train nothing. Returns the planned grid.
        analysis / gradcam: Produce the tables, figure and Grad-CAM figures afterwards.
    """
    from neurogen.classifier.train import train_classifier

    real_path = manifest_path(cfg, "real", root=root)
    if not real_path.is_file():
        raise FileNotFoundError(
            f"{real_path} does not exist. Create it with: python scripts/preprocess.py "
            "(or, for testing: python scripts/make_dummy_data.py, then use --profile smoke)"
        )
    real = read_manifest(real_path)
    grid = experiment_grid(cfg)
    logger.info("Experiment grid: %d runs", len(grid))
    plans = preflight(cfg, real, grid, root)
    logger.info("Pre-flight OK: every training set planned, provenance checks passed.")
    out = results_path(cfg, root)
    if dry_run:
        return pd.DataFrame(grid)

    done = {_key(r.condition, r.real_fraction, r.seed) for r in load_results(out).itertuples()}
    todo = [run for run in grid if _key(**run) not in done]
    logger.info("%d run(s) already in %s, %d to do", len(grid) - len(todo), out, len(todo))

    for i, run in enumerate(todo, 1):
        logger.info("=== run %d/%d: %s ===", i, len(todo), run)
        row = train_classifier(cfg, run["condition"], run["real_fraction"], run["seed"], root=root,
                               real=real, plan=plans[_key(**run)])
        append_result(out, row)
        logger.info("Run done (test_f1=%.4f)", row["test_f1"])

    results = load_results(out)
    if analysis and len(results):
        write_position_baseline(cfg, root, real)
        analyze(out)
    if gradcam and len(results):
        from neurogen.classifier.gradcam import make_gradcam_figures

        make_gradcam_figures(cfg, root)
    return results
