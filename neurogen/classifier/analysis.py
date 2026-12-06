"""Summarise ``experiments.csv`` into tables and figures.

* mean ± std over the classifier seeds per (condition, real_fraction)
* paired differences from ``real_only`` per (fraction, seed), with the effect size and
  how many seeds agree on the sign. With 3 seeds we report effect sizes and
  consistency, **not** significance tests.
* F1 and AUROC against ``real_fraction`` per condition.

Every table carries :data:`VARIANCE_CAVEAT`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VARIANCE_CAVEAT = (
    "Note: the seeds vary the classifier initialisation, the data order and the draw of added images. "
    "They do not measure variation from different patient subsets or independent GAN trainings, "
    "so the std understates the true uncertainty."
)
REPORT_METRICS = ("test_f1", "test_auroc", "test_band_auroc", "test_accuracy", "test_precision", "test_recall")
PAIRED_METRICS = ("test_f1", "test_auroc", "test_band_auroc")
PLOT_METRICS = {"test_f1": "Test F1", "test_auroc": "Test AUROC", "test_band_auroc": "Test band AUROC (mid-stack)"}
GRID_KEY = ["condition", "real_fraction", "seed"]


def available(results: pd.DataFrame, metrics) -> list[str]:
    """The metrics that exist in ``results`` and have at least one value."""
    return [m for m in metrics if m in results.columns and pd.to_numeric(results[m], errors="coerce").notna().any()]


class CountMismatchError(ValueError):
    """Augmentation conditions of one (fraction, seed) added different numbers of images."""


def check_count_matching(results: pd.DataFrame) -> None:
    """Every augmentation condition in a (fraction, seed) pair must add identical per-label counts,
    and every condition of a fraction must use the same number of real images."""
    problems = []
    for (fraction, seed), group in results.groupby(["real_fraction", "seed"]):
        if group["n_real_train"].nunique() > 1:
            problems.append(f"f={fraction:g} seed={seed}: n_real_train differs {group['n_real_train'].tolist()}")
        aug = group[group["condition"] != "real_only"]
        for col in ("n_added_label_0", "n_added_label_1"):
            if aug[col].nunique() > 1:
                problems.append(f"f={fraction:g} seed={seed}: {col} differs "
                                f"{dict(zip(aug['condition'], aug[col]))}")
    if problems:
        raise CountMismatchError("Added-image counts are not matched:\n  - " + "\n  - ".join(problems))


def summarize(results: pd.DataFrame, metrics=REPORT_METRICS) -> pd.DataFrame:
    """Mean, std and n over seeds for each (condition, real_fraction)."""
    order = list(dict.fromkeys(results["condition"]))
    metrics = available(results, metrics)
    agg = results.groupby(["condition", "real_fraction"])[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = results.groupby(["condition", "real_fraction"])["seed"].nunique()
    agg = agg.reset_index()
    agg["condition"] = pd.Categorical(agg["condition"], order, ordered=True)
    return agg.sort_values(["real_fraction", "condition"]).reset_index(drop=True).assign(
        condition=lambda d: d["condition"].astype(str))


def paired_differences(results: pd.DataFrame, metrics=PAIRED_METRICS,
                       baseline: str = "real_only") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Differences from ``baseline`` within each (real_fraction, seed).

    Returns:
        ``(per_seed, summary)``. ``summary`` has, per condition and fraction and metric:
        the mean and std of the paired difference, the paired effect size
        ``d_z = mean / std``, and ``n_better`` / ``n_pairs`` (seeds where the condition beat
        the baseline).
    """
    metrics = available(results, metrics)
    base = results[results["condition"] == baseline].set_index(["real_fraction", "seed"])
    rows = []
    for _, r in results[results["condition"] != baseline].iterrows():
        key = (r["real_fraction"], r["seed"])
        if key not in base.index:
            continue
        for m in metrics:
            rows.append({"condition": r["condition"], "real_fraction": r["real_fraction"], "seed": r["seed"],
                         "metric": m, "diff": r[m] - base.loc[key, m]})
    per_seed = pd.DataFrame(rows, columns=["condition", "real_fraction", "seed", "metric", "diff"])
    if per_seed.empty:
        return per_seed, pd.DataFrame(columns=["condition", "real_fraction", "metric", "mean_diff", "std_diff",
                                               "effect_size_dz", "n_better", "n_pairs"])
    g = per_seed.groupby(["condition", "real_fraction", "metric"])["diff"]
    summary = pd.DataFrame({
        "mean_diff": g.mean(),
        "std_diff": g.std(),
        "n_better": g.apply(lambda d: int((d > 0).sum())),
        "n_pairs": g.size(),
    }).reset_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        summary["effect_size_dz"] = summary["mean_diff"] / summary["std_diff"].replace(0, np.nan)
    cols = ["condition", "real_fraction", "metric", "mean_diff", "std_diff", "effect_size_dz", "n_better", "n_pairs"]
    return per_seed, summary[cols]


def _fmt(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "n/a"
    return f"{mean:.3f} ± {std:.3f}" if not pd.isna(std) else f"{mean:.3f}"


def markdown_report(summary: pd.DataFrame, paired: pd.DataFrame, baseline: pd.DataFrame | None = None) -> str:
    """The results table (mean ± std), the position-only baseline and the paired differences, with the caveat."""
    cols = [m for m in ("test_f1", "test_auroc", "test_band_auroc", "test_accuracy") if f"{m}_mean" in summary]
    names = {"test_f1": "test F1", "test_auroc": "test AUROC", "test_band_auroc": "band AUROC",
             "test_accuracy": "test accuracy"}
    lines = ["# Classification results (real test set)", "",
             "Mean ± std over classifier seeds. Model selection on real validation F1; test evaluated once.", "",
             "| real fraction | condition | n seeds | " + " | ".join(names[c] for c in cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    for _, r in summary.iterrows():
        lines.append(f"| {r['real_fraction']:g} | {r['condition']} | {int(r['n_seeds'])} | "
                     + " | ".join(_fmt(r[f"{c}_mean"], r[f"{c}_std"]) for c in cols) + " |")
    if "test_band_auroc" in cols:
        lines += ["", "Band AUROC = AUROC on mid-stack test slices only (relative slice position in the "
                      "configured band), where slice position separates the classes much less (dataset report §5)."]
    if baseline is not None and len(baseline):
        lines += ["", "## Position-only baseline (depth-3 tree on relative slice position)", "",
                  "| real fraction | test F1 | test AUROC | band AUROC |", "|---|---|---|---|"]
        for _, b in baseline.iterrows():
            lines.append(f"| {b['real_fraction']:g} | {_fmt(b['test_f1'], np.nan)} | {_fmt(b['test_auroc'], np.nan)} | "
                         f"{_fmt(b['test_band_auroc'], np.nan)} |")
        lines += ["", "A classifier only shows real tumor detection where it clearly beats this baseline, "
                      "especially on band AUROC."]
    lines += ["", VARIANCE_CAVEAT, "", "## Paired difference from real_only (same fraction and seed)", "",
              "| real fraction | condition | metric | mean diff ± std | effect size d_z | seeds better |",
              "|---|---|---|---|---|---|"]
    for _, r in paired.iterrows():
        dz = "n/a" if pd.isna(r["effect_size_dz"]) else f"{r['effect_size_dz']:.2f}"
        lines.append(f"| {r['real_fraction']:g} | {r['condition']} | {r['metric']} | "
                     f"{_fmt(r['mean_diff'], r['std_diff'])} | {dz} | {int(r['n_better'])}/{int(r['n_pairs'])} |")
    lines += ["", "With only a few seeds these are effect sizes and sign consistency, not significance tests.",
              "", VARIANCE_CAVEAT, ""]
    return "\n".join(lines)


def plot_metrics_vs_fraction(summary: pd.DataFrame, path: str | Path, baseline: pd.DataFrame | None = None) -> Path:
    """F1, AUROC and band AUROC (mean ± std) against real_fraction, one line per condition.

    The position-only baseline, when given, is drawn as a dashed black line.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [m for m in PLOT_METRICS if f"{m}_mean" in summary and summary[f"{m}_mean"].notna().any()]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 4.2), squeeze=False)
    axes = axes[0]
    for ax, metric in zip(axes, metrics):
        title = PLOT_METRICS[metric]
        for cond, g in summary.groupby("condition", sort=False):
            g = g.sort_values("real_fraction")
            ax.errorbar(g["real_fraction"], g[f"{metric}_mean"], yerr=g[f"{metric}_std"].fillna(0),
                        marker="o", capsize=4, label=cond)
        if baseline is not None and len(baseline) and metric in baseline:
            b = baseline.sort_values("real_fraction")
            ax.plot(b["real_fraction"], b[metric], "k--", marker="x", label="position-only baseline")
        ax.set_xlabel("real training fraction")
        ax.set_ylabel(title)
        ax.set_xticks(sorted(summary["real_fraction"].unique()))
        ax.grid(alpha=0.3)
        ax.set_title(f"{title} vs real-data fraction")
    axes[0].legend(fontsize=8)
    fig.text(0.5, -0.02, VARIANCE_CAVEAT, ha="center", va="top", fontsize=7, wrap=True)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def analyze(results_csv: str | Path, out_dir: str | Path | None = None) -> dict[str, Path]:
    """Write ``summary.csv``, ``paired_differences*.csv``, ``results_table.md`` and the figure."""
    results_csv = Path(results_csv)
    out_dir = Path(out_dir) if out_dir is not None else results_csv.parent
    results = pd.read_csv(results_csv, keep_default_na=False, na_values=[""])
    baseline_csv = results_csv.parent / "position_baseline.csv"
    baseline = pd.read_csv(baseline_csv) if baseline_csv.is_file() else None
    check_count_matching(results)
    summary = summarize(results)
    per_seed, paired = paired_differences(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": out_dir / "summary.csv",
        "paired_per_seed": out_dir / "paired_differences_per_seed.csv",
        "paired": out_dir / "paired_differences.csv",
        "table": out_dir / "results_table.md",
    }
    summary.to_csv(paths["summary"], index=False)
    per_seed.to_csv(paths["paired_per_seed"], index=False)
    paired.to_csv(paths["paired"], index=False)
    paths["table"].write_text(markdown_report(summary, paired, baseline), encoding="utf-8")
    paths["figure"] = plot_metrics_vs_fraction(summary, out_dir / "figures" / "metrics_vs_fraction.png", baseline)
    logger.info("Analysis written to %s", out_dir)
    return paths
