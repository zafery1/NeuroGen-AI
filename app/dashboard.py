"""NeuroGen AI dashboard.

Run with:  streamlit run app/dashboard.py
           streamlit run app/dashboard.py -- --profile smoke     # view the smoke-test outputs

Reads only files on disk: results/<size>/experiments.csv (+ analysis outputs), the
manifests, sample images, QA reports and Grad-CAM figures. It never trains models.
Every page copes with missing files (for example no diffusion, or no results yet).

Environment variables (optional): ``NEUROGEN_PROFILE`` (e.g. ``smoke``) and
``NEUROGEN_ROOT`` (directory that relative paths are anchored at; default repo root).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `streamlit run app/dashboard.py` without pip install -e
    sys.path.insert(0, str(REPO_ROOT))

from neurogen.classifier.analysis import VARIANCE_CAVEAT, paired_differences, summarize  # noqa: E402
from neurogen.common.config import load_config, manifest_path, resolve_path  # noqa: E402
from neurogen.common.image_io import load_grayscale  # noqa: E402
from neurogen.common.manifest import LABEL_NAMES, read_manifest  # noqa: E402
from neurogen.common.splits import split_summary  # noqa: E402

PAGES = ("Dataset summary", "Real vs synthetic samples", "Quality scores", "Results", "Grad-CAM gallery")
SCORE_COLUMNS = ("recon_error", "max_ssim_to_train")


def _cli_profile() -> str | None:
    args = sys.argv[1:]
    if "--profile" in args and args.index("--profile") + 1 < len(args):
        return args[args.index("--profile") + 1]
    return os.environ.get("NEUROGEN_PROFILE") or None


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float, manifest: bool = False) -> pd.DataFrame:  # noqa: ARG001 (cache key)
    if manifest:
        return read_manifest(path, validate=False)
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def read_table(path: Path, manifest: bool = False) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return _read_csv(str(path), path.stat().st_mtime, manifest)
    except Exception as exc:  # a broken file should not take the whole dashboard down
        st.error(f"Could not read {path}: {exc}")
        return None


def show_grid(rows: pd.DataFrame, root: Path, n: int = 8, seed: int = 0, caption_col: str | None = None) -> None:
    if rows is None or rows.empty:
        st.caption("No images.")
        return
    pick = rows.sort_values("image_id").sample(n=min(n, len(rows)), random_state=seed)
    images, captions = [], []
    for _, r in pick.iterrows():
        path = root / r["image_path"]
        if path.is_file():
            images.append(load_grayscale(path))
            captions.append(str(r[caption_col]) if caption_col else str(r["image_id"])[-12:])
    if images:
        st.image(images, width=96, caption=captions, clamp=True)
    else:
        st.caption("Image files not found on disk.")


def page_dataset(cfg: dict, root: Path) -> None:
    st.header("Dataset summary")
    real = read_table(manifest_path(cfg, "real", root=root), manifest=True)
    if real is None:
        st.info(f"No real manifest at {manifest_path(cfg, 'real', root=root)} yet (scripts/preprocess.py).")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Images", len(real))
    c2.metric("Patients", real["patient_id"].nunique())
    c3.metric("Tumor share", f"{(real['label'] == 1).mean():.1%}")
    st.subheader("Images and patients per split (patient-level split)")
    st.dataframe(split_summary(real))
    st.caption("Labels: " + ", ".join(f"{k} = {v}" for k, v in LABEL_NAMES.items()))
    report = root / "docs" / "dataset_report.md"
    if report.is_file():
        with st.expander("Dataset report (docs/dataset_report.md)"):
            st.markdown(report.read_text(encoding="utf-8"))


def _synthetic_manifests(cfg: dict, root: Path) -> list[Path]:
    mdir = resolve_path(cfg, "manifest_dir", root)
    return sorted(p for p in mdir.glob("synthetic_*_f*.csv") if not p.stem.endswith("_unscored"))


def page_samples(cfg: dict, root: Path) -> None:
    st.header("Real vs synthetic samples")
    n = st.slider("Images per row", 4, 16, 8)
    seed = st.number_input("Sample seed", 0, 10_000, 0)
    real = read_table(manifest_path(cfg, "real", root=root), manifest=True)
    st.subheader("Real (train split)")
    if real is None:
        st.info("No real manifest yet.")
    else:
        for label, name in LABEL_NAMES.items():
            st.markdown(f"**{name}**")
            show_grid(real[(real["split"] == "train") & (real["label"] == label)], root, n, seed)

    st.subheader("Synthetic")
    files = _synthetic_manifests(cfg, root)
    if not files:
        st.info("No synthetic manifests yet (scripts/sample_gan.py, scripts/sample_diffusion.py).")
        return
    chosen = st.selectbox("Synthetic manifest", files, format_func=lambda p: p.name)
    synth = read_table(chosen, manifest=True)
    if synth is None:
        return
    statuses = sorted(synth["quality_status"].unique())
    status = st.radio("Quality status", ["all", *statuses], horizontal=True)
    if status != "all":
        synth = synth[synth["quality_status"] == status]
    for label, name in LABEL_NAMES.items():
        st.markdown(f"**{name}** (generated with this label)")
        show_grid(synth[synth["label"] == label], root, n, seed, caption_col="quality_status")


def page_quality(cfg: dict, root: Path) -> None:
    import matplotlib.pyplot as plt

    st.header("Quality-score distributions")
    files = _synthetic_manifests(cfg, root)
    if not files:
        st.info("No synthetic manifests yet.")
    else:
        chosen = st.selectbox("Scored manifest", files, format_func=lambda p: p.name, key="qa_manifest")
        synth = read_table(chosen, manifest=True)
        if synth is not None:
            rates = (synth.assign(passed=synth["quality_status"] == "passed")
                     .groupby("label")["passed"].agg(["mean", "size"])
                     .rename(columns={"mean": "pass_rate", "size": "n_images"}))
            st.subheader("Pass rate per class")
            st.dataframe(rates)
            present = [c for c in SCORE_COLUMNS if c in synth.columns]
            if not present:
                st.info("This manifest has no score columns yet (scripts/assess_quality.py).")
            for col in present:
                values = pd.to_numeric(synth[col], errors="coerce")
                fig, ax = plt.subplots(figsize=(6, 3))
                for status, g in synth.assign(v=values).groupby("quality_status"):
                    ax.hist(g["v"].dropna(), bins=40, alpha=0.6, label=status)
                ax.set_xlabel(col)
                ax.set_ylabel("images")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

    st.subheader("Quality reports (quality_report.json)")
    reports = sorted((resolve_path(cfg, "runs_dir", root) / "quality").glob("*/quality_report.json"))
    if not reports:
        st.info("No quality_report.json yet (scripts/assess_quality.py).")
        return
    chosen = st.selectbox("Report", reports, format_func=lambda p: p.parent.name)
    st.json(json.loads(chosen.read_text(encoding="utf-8")))
    st.caption("The latent Fréchet distance uses our own autoencoder, so it replaces FID and is not "
               "comparable with published FID values.")


def page_results(cfg: dict, root: Path) -> None:
    st.header("Results on the real test set")
    results_dir = resolve_path(cfg, "results_dir", root)
    results = read_table(results_dir / "experiments.csv")
    if results is None or results.empty:
        st.info(f"No {results_dir / 'experiments.csv'} yet (python scripts/run_experiments.py).")
        return
    n_runs = len(results)
    st.write(f"{n_runs} classifier run(s). Model selection on real validation F1; test evaluated once per run.")

    summary = summarize(results)
    st.subheader("Mean ± std over seeds")
    view = summary[["real_fraction", "condition", "n_seeds"]].copy()
    for m in [c for c in ("test_f1", "test_auroc", "test_band_auroc", "test_accuracy") if f"{c}_mean" in summary]:
        view[m] = [f"{a:.3f} ± {b:.3f}" if pd.notna(b) else f"{a:.3f}"
                   for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
    st.dataframe(view, hide_index=True)
    st.warning(VARIANCE_CAVEAT)
    if "test_band_auroc_mean" in summary:
        st.caption("test_band_auroc = AUROC on mid-stack test slices only, where slice position separates the "
                   "classes much less (slice-position shortcut, dataset report §5).")
    baseline = read_table(results_dir / "position_baseline.csv")
    if baseline is not None and not baseline.empty:
        st.subheader("Position-only baseline (depth-3 tree on relative slice position)")
        st.dataframe(baseline.round(4), hide_index=True)
        st.caption("A classifier only shows real tumor detection where it clearly beats this baseline, "
                   "especially on band AUROC.")

    figure = results_dir / "figures" / "metrics_vs_fraction.png"
    if figure.is_file():
        st.image(str(figure), caption="F1 and AUROC against the real-data fraction")
    else:
        for metric in ("test_f1", "test_auroc"):
            st.markdown(f"**{metric}**")
            if f"{metric}_mean" in summary:
                st.line_chart(summary.pivot(index="real_fraction", columns="condition", values=f"{metric}_mean"))

    _, paired = paired_differences(results)
    st.subheader("Paired difference from real_only (same fraction and seed)")
    if paired.empty:
        st.info("Needs real_only and at least one augmented condition for the same fraction and seed.")
    else:
        st.dataframe(paired.round(4), hide_index=True)
        st.caption("Effect size d_z = mean paired difference / its std. 'n_better' = seeds where the condition "
                   "beat real_only. With 3 seeds these are effect sizes and consistency, not significance tests.")
        st.warning(VARIANCE_CAVEAT)

    with st.expander("All runs (experiments.csv)"):
        st.dataframe(results, hide_index=True)


def page_gradcam(cfg: dict, root: Path) -> None:
    st.header("Grad-CAM gallery")
    gdir = resolve_path(cfg, "results_dir", root) / "gradcam"
    figures = sorted(gdir.glob("*.png"))
    if not figures:
        st.info("No Grad-CAM figures yet. They are made after the grid by scripts/run_experiments.py "
                "(or with --analyze-only).")
        return
    index = read_table(gdir / "index.csv")
    st.caption("Hand-written Grad-CAM on layer4 for the predicted class. Top row: test image; bottom row: overlay. "
               "real_only vs the augmented condition with the best mean *validation* F1.")
    fractions = sorted({p.name.split("_")[0] for p in figures})
    fraction = st.selectbox("Real fraction", fractions)
    for path in [p for p in figures if p.name.startswith(fraction + "_")]:
        st.image(str(path), caption=path.stem)
    if index is not None:
        with st.expander("Which runs these come from"):
            st.dataframe(index, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="NeuroGen AI", layout="wide")
    st.title("NeuroGen AI")
    st.caption("Does synthetic MRI augmentation help tumor classification when real data is scarce?")
    root = Path(os.environ.get("NEUROGEN_ROOT", REPO_ROOT))
    profile = _cli_profile()
    image_size = st.sidebar.selectbox("Image size", (64, 128))
    try:
        cfg = load_config(profile=profile, overrides=[f"project.image_size={image_size}"])
    except Exception as exc:
        st.error(f"Could not load config.yaml: {exc}")
        return
    st.sidebar.caption(f"Profile: {profile or 'default'} · root: {root}")
    page = st.sidebar.radio("Page", PAGES)
    {
        "Dataset summary": page_dataset,
        "Real vs synthetic samples": page_samples,
        "Quality scores": page_quality,
        "Results": page_results,
        "Grad-CAM gallery": page_gradcam,
    }[page](cfg, root)


main()
