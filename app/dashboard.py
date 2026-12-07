"""NeuroGen AI dashboard.

Run with:  streamlit run app/dashboard.py
           streamlit run app/dashboard.py -- --profile smoke

Reads files on disk only; it never trains models.
Optional environment variables: NEUROGEN_PROFILE and NEUROGEN_ROOT.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurogen.classifier.analysis import VARIANCE_CAVEAT, paired_differences, summarize  # noqa: E402
from neurogen.common.config import load_config, manifest_path, resolve_path  # noqa: E402
from neurogen.common.image_io import load_grayscale  # noqa: E402
from neurogen.common.manifest import LABEL_NAMES, read_manifest  # noqa: E402
from neurogen.common.splits import split_summary  # noqa: E402

PAGES = ("Dataset summary", "Real vs synthetic samples", "Quality scores", "Results", "Grad-CAM gallery")
PAGE_TAGS = {
    "Dataset summary": "M1",
    "Real vs synthetic samples": "M2",
    "Quality scores": "M4",
    "Results": "M5",
    "Grad-CAM gallery": "M5",
}
SCORE_COLUMNS = ("recon_error", "max_ssim_to_train")

CYAN, TEAL, AMBER, MUTED, PANEL, LINE = "#22D3EE", "#2DD4BF", "#F59E0B", "#94A3B8", "#111B2E", "#1E2A44"
PALETTE = [CYAN, AMBER, TEAL, "#A78BFA"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: 'IBM Plex Sans', sans-serif; }}
.block-container {{ padding-top: 2rem; max-width: 1320px; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0D1628 0%, #0A1120 100%); border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 6px 10px; border-radius: 8px; margin-bottom: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: {PANEL}; }}
h1, h2, h3 {{ font-family: 'IBM Plex Sans', sans-serif; letter-spacing: -0.01em; }}
.ng-hero {{ position: relative; overflow: hidden; border: 1px solid {LINE}; border-radius: 16px; padding: 26px 30px;
  background: radial-gradient(120% 140% at 100% 0%, rgba(34,211,238,0.16) 0%, rgba(10,17,32,0) 55%), {PANEL}; margin-bottom: 8px; }}
.ng-hero .row {{ display: flex; align-items: center; gap: 16px; }}
.ng-hero h1 {{ margin: 0; padding: 0; font-size: 2.1rem; font-weight: 600; color: #F1F5F9; }}
.ng-hero .sub {{ color: {MUTED}; margin: 6px 0 14px 0; font-size: 1rem; }}
.ng-hero .pulse {{ position: absolute; right: 24px; top: 18px; opacity: 0.55; }}
.ng-chip {{ display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; padding: 3px 10px;
  border-radius: 999px; border: 1px solid {LINE}; color: {MUTED}; margin-right: 6px; }}
.ng-chip.live {{ color: {CYAN}; border-color: rgba(34,211,238,0.4); }}
.ng-chip.warn {{ color: {AMBER}; border-color: rgba(245,158,11,0.4); }}
.ng-section {{ margin: 26px 0 10px 0; }}
.ng-section .k {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: {CYAN}; }}
.ng-section .t {{ font-size: 1.35rem; font-weight: 600; color: #F1F5F9; margin-top: 2px; }}
.ng-section .d {{ color: {MUTED}; font-size: 0.92rem; margin-top: 2px; }}
.ng-report {{ margin: 34px 0 10px 0; padding-top: 18px; border-top: 1px solid {LINE}; }}
.ng-report .k {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: {AMBER}; }}
.ng-report .t {{ font-size: 1.35rem; font-weight: 600; color: #F1F5F9; margin-top: 2px; }}
.ng-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 8px 0 6px 0; }}
.ng-card {{ background: {PANEL}; border: 1px solid {LINE}; border-left: 3px solid {CYAN}; border-radius: 12px; padding: 16px 18px; }}
.ng-card .v {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.9rem; font-weight: 500; color: #F8FAFC; line-height: 1.1; }}
.ng-card .l {{ color: {MUTED}; font-size: 0.82rem; margin-top: 6px; text-transform: uppercase; letter-spacing: 0.08em; }}
.ng-brand {{ display: flex; align-items: center; gap: 10px; padding: 4px 0 14px 0; border-bottom: 1px solid {LINE}; margin-bottom: 14px; }}
.ng-brand .n {{ font-weight: 600; font-size: 1.1rem; color: #F1F5F9; }}
.ng-brand .s {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: {MUTED}; letter-spacing: 0.1em; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 10px; }}
[data-testid="stImage"] img {{ border-radius: 6px; }}
[data-testid="stExpander"] {{ border: 1px solid {LINE}; border-radius: 10px; background: {PANEL}; }}
</style>
"""

LOGO = f"""<svg width="34" height="34" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect x="1" y="1" width="32" height="32" rx="9" stroke="{CYAN}" stroke-width="1.6"/>
<path d="M17 8c-4.4 0-7.5 3-7.5 7 0 2 .8 3.6 2 4.8V25h11v-5.2c1.2-1.2 2-2.8 2-4.8 0-4-3.1-7-7.5-7z" stroke="{CYAN}" stroke-width="1.5"/>
<path d="M12.5 15.5h2.5l1.5-3 2 6 1.5-3h2.5" stroke="{TEAL}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

PULSE = f"""<svg class="pulse" width="260" height="60" viewBox="0 0 260 60" fill="none" xmlns="http://www.w3.org/2000/svg">
<path d="M0 32h70l10-18 14 36 12-28 8 10h146" stroke="{CYAN}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


def _cli_profile() -> str | None:
    args = sys.argv[1:]
    if "--profile" in args and args.index("--profile") + 1 < len(args):
        return args[args.index("--profile") + 1]
    return os.environ.get("NEUROGEN_PROFILE") or None


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def section(kicker: str, title: str, description: str = "") -> None:
    desc = f'<div class="d">{description}</div>' if description else ""
    html(f'<div class="ng-section"><div class="k">{kicker}</div><div class="t">{title}</div>{desc}</div>')


def report_header(member: str, title: str) -> None:
    html(f'<div class="ng-report"><div class="k">Report · {member}</div><div class="t">{title}</div></div>')


def cards(items: list[tuple[str, str]]) -> None:
    body = "".join(f'<div class="ng-card"><div class="v">{v}</div><div class="l">{label}</div></div>' for label, v in items)
    html(f'<div class="ng-cards">{body}</div>')


def pct(value) -> str:
    return "–" if value is None else f"{float(value):.1%}"


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float, manifest: bool = False) -> pd.DataFrame:  # noqa: ARG001
    if manifest:
        return read_manifest(path, validate=False)
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def read_table(path: Path, manifest: bool = False) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return _read_csv(str(path), path.stat().st_mtime, manifest)
    except Exception as exc:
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
        st.image(images, width=104, caption=captions, clamp=True)
    else:
        st.caption("Image files not found on disk.")


def _dark_axes(fig, ax) -> None:
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(LINE)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color("#E2E8F0")
    ax.grid(color=LINE, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def _runs(cfg: dict, root: Path, component: str, pattern: str) -> list[Path]:
    base = resolve_path(cfg, "runs_dir", root) / component
    return sorted((p for p in base.glob(pattern) if p.is_dir()), reverse=True)


# ---------------------------------------------------------------- M1
def page_dataset(cfg: dict, root: Path) -> None:
    section("Member 1 · Data", "Dataset summary", "Real LGG MRI slices, split by patient.")
    real = read_table(manifest_path(cfg, "real", root=root), manifest=True)
    if real is None:
        st.info(f"No real manifest at {manifest_path(cfg, 'real', root=root)} yet (scripts/preprocess.py).")
        return
    cards([
        ("MRI slices", f"{len(real):,}"),
        ("Patients", f"{real['patient_id'].nunique()}"),
        ("Tumor share", f"{(real['label'] == 1).mean():.1%}"),
    ])
    section("Splits", "Images and patients per split")
    st.dataframe(split_summary(real))

    report_header("Member 1", "Dataset report")
    report = root / "docs" / "dataset_report.md"
    if report.is_file():
        with st.expander("docs/dataset_report.md", expanded=False):
            st.markdown(report.read_text(encoding="utf-8"))
    else:
        st.info("No docs/dataset_report.md yet.")


# ---------------------------------------------------------------- M2
def _synthetic_manifests(cfg: dict, root: Path) -> list[Path]:
    mdir = resolve_path(cfg, "manifest_dir", root)
    return sorted(p for p in mdir.glob("synthetic_*_f*.csv") if not p.stem.endswith("_unscored"))


def _gan_report(cfg: dict, root: Path) -> None:
    import matplotlib.pyplot as plt

    report_header("Member 2", "GAN training report")
    runs = _runs(cfg, root, "gan", "gan_*_train_f*")
    if not runs:
        st.info("No GAN training runs yet (scripts/train_gan.py).")
        return
    run = st.selectbox("GAN run", runs, format_func=lambda p: p.name, key="gan_run")
    metrics = read_table(run / "metrics.csv")
    training = read_table(run / "training_data.csv")
    if metrics is None or metrics.empty:
        st.info("This run has no metrics.csv.")
        return
    wide = metrics.pivot_table(index="step", columns="name", values="value")
    last = wide.ffill().iloc[-1]
    items = [("Epochs", f"{int(wide.index.max())}")]
    if training is not None:
        items.append(("Training slices", f"{len(training):,}"))
    for key, label in (("d_real_mean", "Final D(real)"), ("d_fake_mean", "Final D(fake)")):
        if key in last:
            items.append((label, f"{last[key]:.2f}"))
    cards(items)

    groups = [("Losses", ["loss_d", "loss_g"]),
              ("Discriminator output", ["d_real_mean", "d_fake_mean"]),
              ("Sample diversity", [c for c in wide.columns if c.startswith("diversity_")])]
    cols = st.columns(3)
    for slot, (title, names) in zip(cols, groups):
        names = [n for n in names if n in wide.columns]
        if not names:
            continue
        fig, ax = plt.subplots(figsize=(4.4, 3))
        _dark_axes(fig, ax)
        for i, name in enumerate(names):
            series = wide[name].dropna()
            ax.plot(series.index, series.values, color=PALETTE[i % len(PALETTE)], linewidth=1.4, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.legend(facecolor=PANEL, edgecolor=LINE, labelcolor=MUTED, fontsize=8)
        slot.pyplot(fig)
        plt.close(fig)

    samples = sorted((run / "samples").glob("samples_step_*.png"))
    if samples:
        st.image(str(samples[-1]), caption=f"Generated samples, epoch {int(samples[-1].stem.split('_')[-1])}",
                 width=520)


def page_samples(cfg: dict, root: Path) -> None:
    section("Member 2 · GAN", "Real vs synthetic samples")
    c1, c2 = st.columns(2)
    n = c1.slider("Images per row", 4, 16, 8)
    seed = c2.number_input("Sample seed", 0, 10_000, 0)
    real = read_table(manifest_path(cfg, "real", root=root), manifest=True)
    section("Real", "Training split")
    if real is None:
        st.info("No real manifest yet.")
    else:
        for label, name in LABEL_NAMES.items():
            st.markdown(f"**{name}**")
            show_grid(real[(real["split"] == "train") & (real["label"] == label)], root, n, seed)

    section("Synthetic", "Generated images")
    files = _synthetic_manifests(cfg, root)
    if not files:
        st.info("No synthetic manifests yet (scripts/sample_gan.py).")
    else:
        chosen = st.selectbox("Synthetic manifest", files, format_func=lambda p: p.name)
        synth = read_table(chosen, manifest=True)
        if synth is not None:
            statuses = sorted(synth["quality_status"].unique())
            status = st.radio("Quality status", ["all", *statuses], horizontal=True)
            if status != "all":
                synth = synth[synth["quality_status"] == status]
            for label, name in LABEL_NAMES.items():
                st.markdown(f"**{name}**")
                show_grid(synth[synth["label"] == label], root, n, seed, caption_col="quality_status")

    _gan_report(cfg, root)


# ---------------------------------------------------------------- M4
def _quality_report(cfg: dict, root: Path) -> None:
    report_header("Member 4", "Quality report")
    reports = sorted((resolve_path(cfg, "runs_dir", root) / "quality").glob("*/quality_report.json"), reverse=True)
    if not reports:
        st.info("No quality_report.json yet (scripts/assess_quality.py).")
        return
    chosen = st.selectbox("Report", reports, format_func=lambda p: p.parent.name)
    report = json.loads(chosen.read_text(encoding="utf-8"))
    overall = report.get("overall", {})
    fd = overall.get("latent_frechet_distance", {})
    items = [("Images scored", f"{overall.get('n', 0):,}"),
             ("Pass rate", pct(overall.get("pass_rate"))),
             ("Real val sanity", pct(report.get("real_val_sanity_pass_rate")))]
    if fd.get("synthetic_vs_real_val") is not None:
        items.append(("Latent FD (ref.)",
                      f"{fd['synthetic_vs_real_val']:.1f} ({fd.get('real_train_vs_real_val (reference)') or 0:.1f})"))
    cards(items)

    per_label = report.get("per_label", {})
    if per_label:
        rows = []
        for name, s in per_label.items():
            rows.append({
                "label": name,
                "images": s.get("n"),
                "pass rate": pct(s.get("pass_rate")),
                "rejected: recon error": s.get("rejected_recon_error"),
                "rejected: low SSIM": s.get("rejected_low_ssim"),
                "rejected: duplicate": s.get("rejected_duplicate"),
                "mean max SSIM to train": s.get("max_ssim_to_train_mean"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    histograms = chosen.parent / "figures" / "score_histograms.png"
    if histograms.is_file():
        st.image(str(histograms), caption="Score distributions and thresholds")
    with st.expander("Full quality_report.json"):
        st.json(report)


def page_quality(cfg: dict, root: Path) -> None:
    import matplotlib.pyplot as plt

    section("Member 4 · Quality", "Quality scores")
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
            section("Filter", "Pass rate per class")
            st.dataframe(rates)
            present = [c for c in SCORE_COLUMNS if c in synth.columns]
            if not present:
                st.info("This manifest has no score columns yet (scripts/assess_quality.py).")
            cols = st.columns(max(len(present), 1))
            for slot, col in zip(cols, present):
                values = pd.to_numeric(synth[col], errors="coerce")
                fig, ax = plt.subplots(figsize=(6, 3.2))
                _dark_axes(fig, ax)
                for i, (status, g) in enumerate(synth.assign(v=values).groupby("quality_status")):
                    ax.hist(g["v"].dropna(), bins=40, alpha=0.75, label=status, color=PALETTE[i % len(PALETTE)])
                ax.set_xlabel(col)
                ax.set_ylabel("images")
                ax.legend(facecolor=PANEL, edgecolor=LINE, labelcolor=MUTED)
                slot.pyplot(fig)
                plt.close(fig)

    _quality_report(cfg, root)


# ---------------------------------------------------------------- M5
def page_results(cfg: dict, root: Path) -> None:
    section("Member 5 · Classification", "Results on the real test set")
    results_dir = resolve_path(cfg, "results_dir", root)
    results = read_table(results_dir / "experiments.csv")
    if results is None or results.empty:
        st.info(f"No {results_dir / 'experiments.csv'} yet (python scripts/run_experiments.py).")
        return

    summary = summarize(results)
    f1 = summary["test_f1_mean"].dropna() if "test_f1_mean" in summary else pd.Series(dtype=float)
    items = [("Classifier runs", f"{len(results)}"), ("Conditions", f"{results['condition'].nunique()}")]
    if "seed" in results:
        items.append(("Seeds", f"{results['seed'].nunique()}"))
    if not f1.empty:
        items.append(("Best mean test F1", f"{f1.max():.3f}"))
    cards(items)

    section("Summary", "Mean ± std over seeds")
    view = summary[["real_fraction", "condition", "n_seeds"]].copy()
    for m in [c for c in ("test_f1", "test_auroc", "test_band_auroc", "test_accuracy") if f"{c}_mean" in summary]:
        view[m] = [f"{a:.3f} ± {b:.3f}" if pd.notna(b) else f"{a:.3f}"
                   for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
    st.dataframe(view, hide_index=True)
    st.caption(VARIANCE_CAVEAT)

    baseline = read_table(results_dir / "position_baseline.csv")
    if baseline is not None and not baseline.empty:
        section("Control", "Position-only baseline")
        st.dataframe(baseline.round(4), hide_index=True)

    section("Trend", "Metrics against the real-data fraction")
    figure = results_dir / "figures" / "metrics_vs_fraction.png"
    if figure.is_file():
        st.image(str(figure))
    else:
        cols = st.columns(2)
        for slot, metric in zip(cols, ("test_f1", "test_auroc")):
            if f"{metric}_mean" in summary:
                slot.markdown(f"**{metric}**")
                slot.line_chart(summary.pivot(index="real_fraction", columns="condition", values=f"{metric}_mean"))

    _, paired = paired_differences(results)
    section("Effect", "Paired difference from real_only")
    if paired.empty:
        st.info("Needs real_only and at least one augmented condition for the same fraction and seed.")
    else:
        st.dataframe(paired.round(4), hide_index=True)

    report_header("Member 5", "Results report")
    table = results_dir / "results_table.md"
    if table.is_file():
        with st.expander("results_table.md", expanded=False):
            st.markdown(table.read_text(encoding="utf-8"))
    with st.expander("All runs (experiments.csv)"):
        st.dataframe(results, hide_index=True)


def page_gradcam(cfg: dict, root: Path) -> None:
    section("Member 5 · Explainability", "Grad-CAM gallery", "Top row: test slice. Bottom row: heat-map overlay.")
    gdir = resolve_path(cfg, "results_dir", root) / "gradcam"
    figures = sorted(gdir.glob("*.png"))
    if not figures:
        st.info("No Grad-CAM figures yet (scripts/run_experiments.py).")
        return
    fractions = sorted({p.name.split("_")[0] for p in figures})
    fraction = st.selectbox("Real fraction", fractions)
    for path in [p for p in figures if p.name.startswith(fraction + "_")]:
        st.markdown(f"**{path.stem.split('_', 1)[1]}**")
        st.image(str(path))

    report_header("Member 5", "Grad-CAM report")
    index = read_table(gdir / "index.csv")
    if index is not None:
        with st.expander("Which runs these come from"):
            st.dataframe(index, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="NeuroGen AI", page_icon="🧠", layout="wide")
    html(CSS)
    root = Path(os.environ.get("NEUROGEN_ROOT", REPO_ROOT))
    profile = _cli_profile()

    with st.sidebar:
        html(f'<div class="ng-brand">{LOGO}<div><div class="n">NeuroGen AI</div>'
             f'<div class="s">MRI RESEARCH CONSOLE</div></div></div>')
        page = st.radio("Navigate", PAGES, format_func=lambda p: f"{PAGE_TAGS[p]}  ·  {p}")

    try:
        cfg = load_config(profile=profile)
    except Exception as exc:
        st.error(f"Could not load config.yaml: {exc}")
        return

    html(f'<div class="ng-hero">{PULSE}<div class="row">{LOGO}<h1>NeuroGen AI</h1></div>'
         f'<div class="sub">Does synthetic MRI augmentation improve brain-tumor classification when real data is scarce?</div>'
         f'<span class="ng-chip live">● {cfg["project"]["image_size"]} px</span>'
         f'<span class="ng-chip warn">research use only · not for diagnosis</span></div>')

    {
        "Dataset summary": page_dataset,
        "Real vs synthetic samples": page_samples,
        "Quality scores": page_quality,
        "Results": page_results,
        "Grad-CAM gallery": page_gradcam,
    }[page](cfg, root)


main()
