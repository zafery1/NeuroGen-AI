"""Member 4: score a synthetic manifest and set ``quality_status`` to passed / rejected.

For one ``synthetic_<gan|diffusion>_f<fraction>.csv``:

1. Provenance. Load the generator's own training set (``load_generator_training_data``)
   and the autoencoder of the same fraction (latest ``quality_*_train_f<fraction>`` run,
   or an explicit checkpoint), and check that the autoencoder saw no patient the
   generator did not see (``assert_run_within_patients``).
2. Scores per synthetic image (added as manifest columns):
     recon_error             autoencoder MSE; high = unlike the real training slices
     max_ssim_to_train       SSIM to the most similar image of the generator's training set
                             (same label; shortlisted in latent space)
     nearest_train_image_id  that training image
     is_duplicate            exact pixel copy of a training image, or SSIM > duplicate_ssim_threshold
     reject_reason           why it was rejected ("" if it passed)
     quality_run_id          the autoencoder run that scored it (read by Member 5)
3. Thresholds, calibrated on REAL VAL only (test is never loaded):
     reject if recon_error > the recon_error_percentile-th percentile of real val errors
     reject if is_duplicate (memorised copy)
     reject if max_ssim_to_train < min_ssim_to_train (implausible)
4. Outputs: the scored manifest (the original is kept once as ``*_unscored.csv``; re-running
   re-scores from that copy), and in ``outputs/runs/quality/<run_id>/``:
   ``quality_report.json``, ``figures/score_histograms.png`` and example grids.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from neurogen.common.config import REPO_ROOT, manifest_path, resolve_path  # noqa: E402
from neurogen.common.device import get_device  # noqa: E402
from neurogen.common.experiment_design import required_samples_per_class  # noqa: E402
from neurogen.common.image_io import load_grayscale, uint8_to_tensor  # noqa: E402
from neurogen.common.manifest import LABEL_NAMES, LABELS, SYNTHETIC_SOURCES, read_manifest, write_manifest  # noqa: E402
from neurogen.common.provenance import (  # noqa: E402
    TRAINING_DATA_FILE,
    assert_run_within_patients,
    load_generator_training_data,
)
from neurogen.common.splits import subsample_train_patients  # noqa: E402
from neurogen.common.tracking import RunTracker, load_checkpoint  # noqa: E402
from neurogen.quality.autoencoder import ConvAutoencoder  # noqa: E402
from neurogen.quality.metrics import (  # noqa: E402
    array_hash,
    frechet_distance,
    mean_pairwise_ssim,
    nearest_by_ssim,
    per_image_mse,
)

logger = logging.getLogger(__name__)

SCORE_COLUMNS = ("recon_error", "max_ssim_to_train", "nearest_train_image_id", "is_duplicate",
                 "reject_reason", "quality_run_id")
ENCODE_BATCH = 256
EXAMPLES = 8  # images per example grid row
FID_NOTE = ("latent_frechet_distance is the Frechet distance between Gaussians fitted to OUR autoencoder's "
            "latent vectors. It replaces FID (which needs a pretrained Inception network, not allowed here) and "
            "is NOT comparable with published FID values: compare it only between sets scored by the same "
            "autoencoder, e.g. synthetic vs real val against the real train vs real val reference.")


def run_name(cfg: dict[str, Any]) -> str:
    """Name of an assessment run, e.g. ``assess_f0.25``."""
    return f"assess_f{cfg['quality']['real_fraction']:g}"


def find_autoencoder_checkpoint(cfg: dict[str, Any], fraction: float) -> Path:
    """``best.pt`` of the most recent autoencoder run for ``fraction`` (``quality_*_train_f<fraction>``)."""
    quality_dir = resolve_path(cfg, "runs_dir") / "quality"
    runs = sorted(
        p for p in quality_dir.glob(f"quality_*_train_f{fraction:g}")
        if (p / "checkpoints" / "best.pt").is_file() and (p / TRAINING_DATA_FILE).is_file()
    )
    if not runs:
        raise FileNotFoundError(
            f"No trained autoencoder for real_fraction={fraction:g} in {quality_dir}. Run: "
            f"python scripts/train_autoencoder.py --set quality.real_fraction={fraction:g}"
        )
    return runs[-1] / "checkpoints" / "best.pt"


def load_autoencoder(checkpoint_path: str | Path, device: torch.device) -> tuple[ConvAutoencoder, dict[str, Any]]:
    """Rebuild the autoencoder from a checkpoint (using the config it was trained with)."""
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    model = ConvAutoencoder(ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def load_images(df: pd.DataFrame, root: Path) -> np.ndarray:
    """All images of a manifest as ``uint8 [N, H, W]`` (row order kept)."""
    return np.stack([load_grayscale(root / p) for p in df["image_path"]])


def encode_images(model: ConvAutoencoder, images: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Latent vectors ``[N, D]`` and reconstruction errors ``[N]`` for ``uint8 [N, H, W]`` images."""
    latents, errors = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(images), ENCODE_BATCH):
            x = torch.stack([uint8_to_tensor(im) for im in images[start:start + ENCODE_BATCH]]).to(device)
            z = model.encode(x)
            latents.append(z.cpu().numpy())
            errors.append(per_image_mse(x, model.decode(z)).cpu().numpy())
    return np.concatenate(latents), np.concatenate(errors)


def score_against_train(
    images: np.ndarray, latents: np.ndarray, labels: np.ndarray,
    train_images: np.ndarray, train_latents: np.ndarray, train_labels: np.ndarray, top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per image: highest SSIM to a training image of the same label, and that image's index."""
    best = np.zeros(len(images))
    index = np.full(len(images), -1, dtype=np.int64)
    for label in np.unique(labels):
        rows, refs = np.flatnonzero(labels == label), np.flatnonzero(train_labels == label)
        if len(refs) == 0:
            raise ValueError(f"The generator's training set has no images with label {label}")
        s, i = nearest_by_ssim(images[rows], latents[rows], train_images[refs], train_latents[refs], top_k)
        best[rows], index[rows] = s, refs[i]
    return best, index


def decide(recon_error: np.ndarray, max_ssim: np.ndarray, is_duplicate: np.ndarray,
           thresholds: dict[str, float]) -> list[str]:
    """``reject_reason`` per image ("" = passed); several reasons are joined with ';'."""
    reasons = []
    for err, s, dup in zip(recon_error, max_ssim, is_duplicate):
        r = []
        if thresholds["recon_error"] is not None and err > thresholds["recon_error"]:
            r.append("recon_error")
        if dup:
            r.append("duplicate")
        if s < thresholds["min_ssim_to_train"]:
            r.append("low_ssim")
        reasons.append(";".join(r))
    return reasons


def _label_stats(df: pd.DataFrame) -> dict[str, Any]:
    passed = df["quality_status"] == "passed"
    reasons = df["reject_reason"].fillna("")
    return {
        "n": int(len(df)),
        "pass_rate": round(float(passed.mean()), 4) if len(df) else None,
        "recon_error_mean": round(float(df["recon_error"].mean()), 5),
        "recon_error_std": round(float(df["recon_error"].std(ddof=0)), 5),
        "max_ssim_to_train_mean": round(float(df["max_ssim_to_train"].mean()), 4),
        "duplicate_rate": round(float(df["is_duplicate"].mean()), 4),
        "rejected_recon_error": int(reasons.str.contains("recon_error").sum()),
        "rejected_duplicate": int(reasons.str.contains("duplicate").sum()),
        "rejected_low_ssim": int(reasons.str.contains("low_ssim").sum()),
    }


def _safe_fd(a: np.ndarray, b: np.ndarray) -> float | None:
    return round(frechet_distance(a, b), 4) if len(a) >= 2 and len(b) >= 2 else None


def _save_histograms(path: Path, synth: pd.DataFrame, val_err: np.ndarray, val_ssim: np.ndarray,
                     thresholds: dict[str, float]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(val_err, bins=40, alpha=0.6, density=True, label="real val")
    axes[0].hist(synth["recon_error"], bins=40, alpha=0.6, density=True, label="synthetic")
    if thresholds["recon_error"] is not None:
        axes[0].axvline(thresholds["recon_error"], color="k", ls="--", label="reject above")
    axes[0].set(title="Autoencoder reconstruction error", xlabel="MSE")
    axes[1].hist(val_ssim, bins=40, alpha=0.6, density=True, label="real val")
    axes[1].hist(synth["max_ssim_to_train"], bins=40, alpha=0.6, density=True, label="synthetic")
    axes[1].axvline(thresholds["min_ssim_to_train"], color="k", ls=":", label="reject below")
    axes[1].axvline(thresholds["duplicate_ssim"], color="r", ls="--", label="duplicate above")
    axes[1].set(title="SSIM to nearest generator-training image", xlabel="SSIM")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _save_example_grids(tracker: RunTracker, synth: pd.DataFrame, images: np.ndarray,
                        train_images: np.ndarray, nearest_index: np.ndarray) -> None:
    """Most / least realistic images per label, and duplicates next to their training image."""
    def to_tensor(batch: np.ndarray) -> torch.Tensor:
        return torch.stack([uint8_to_tensor(im) for im in batch])

    for label in LABELS:
        rows = np.flatnonzero(synth["label"].to_numpy() == label)
        if len(rows) == 0:
            continue
        name = LABEL_NAMES[label]
        order = rows[np.argsort(synth["recon_error"].to_numpy()[rows])]
        tracker.save_samples(to_tensor(images[order[:EXAMPLES]]), step=0, nrow=EXAMPLES, tag=f"most_realistic_{name}")
        tracker.save_samples(to_tensor(images[order[::-1][:EXAMPLES]]), step=0, nrow=EXAMPLES,
                             tag=f"least_realistic_{name}")
        dups = rows[synth["is_duplicate"].to_numpy()[rows]][:EXAMPLES]
        if len(dups):  # top row: synthetic duplicate, bottom row: the training image it copies
            pairs = np.concatenate([images[dups], train_images[nearest_index[dups]]])
            tracker.save_samples(to_tensor(pairs), step=0, nrow=len(dups), tag=f"duplicates_{name}")


def assess_and_filter(
    cfg: dict[str, Any],
    synthetic_manifest: str | Path,
    root: str | Path | None = None,
    tracker: RunTracker | None = None,
    autoencoder_checkpoint: str | Path | None = None,
) -> pd.DataFrame:
    """Score and filter one synthetic manifest in place; return the scored manifest.

    Args:
        cfg: Loaded config. ``quality.real_fraction`` must equal the generator's fraction.
        synthetic_manifest: Path to ``synthetic_<source>_f<fraction>.csv``.
        root: Directory that manifest ``image_path`` values are relative to (default: repo root).
        tracker: An already-created ``RunTracker(cfg, "quality", name=run_name(cfg))``; created if None.
        autoencoder_checkpoint: Default: ``best.pt`` of the latest ``quality_*_train_f<fraction>`` run.
    """
    root = Path(root) if root is not None else REPO_ROOT
    q = cfg["quality"]
    fraction = q["real_fraction"]
    device = get_device(cfg["project"]["device"])
    path = Path(synthetic_manifest)
    unscored_path = path.with_name(f"{path.stem}_unscored.csv")
    tracker = tracker if tracker is not None else RunTracker(cfg, "quality", name=run_name(cfg))

    try:
        # --- inputs ----------------------------------------------------------------------
        if unscored_path.is_file():
            logger.info("Re-scoring from the original %s", unscored_path)
            original = read_manifest(unscored_path)
        else:
            original = read_manifest(path)
            write_manifest(original, unscored_path)
        if not original["source"].isin(SYNTHETIC_SOURCES).all():
            raise ValueError(f"{path} contains non-synthetic rows; expected only {SYNTHETIC_SOURCES}")
        sources = sorted(original["source"].unique())
        if len(sources) != 1:
            raise ValueError(f"{path} mixes sources {sources}; score one generator's manifest at a time")
        source = sources[0]
        synth = original.drop(columns=[c for c in SCORE_COLUMNS if c in original.columns]).reset_index(drop=True)

        ckpt_path = Path(autoencoder_checkpoint) if autoencoder_checkpoint else find_autoencoder_checkpoint(cfg, fraction)
        model, ckpt = load_autoencoder(ckpt_path, device)
        ae_run_id = ckpt["run_id"]
        if ckpt["config"]["quality"]["real_fraction"] != fraction:
            raise ValueError(f"{ckpt_path} was trained with quality.real_fraction="
                             f"{ckpt['config']['quality']['real_fraction']}, but this assessment uses {fraction}")

        generation_runs = sorted(synth["generation_run_id"].unique())
        gen_train = pd.concat(
            [load_generator_training_data(cfg, source, run_id) for run_id in generation_runs]
        ).drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
        # the autoencoder must not have seen any patient the generator did not see
        assert_run_within_patients(cfg, "quality", ae_run_id, gen_train["patient_id"],
                                   runs_dir=ckpt_path.resolve().parents[3])

        real = read_manifest(manifest_path(cfg, "real", root=root))
        val = real[(real["source"] == "real") & (real["split"] == "val")].sort_values("image_id").reset_index(drop=True)
        logger.info("Scoring %d %s images (fraction %g) with autoencoder %s against %d generator-training images; "
                    "calibrating on %d real val images", len(synth), source, fraction, ae_run_id, len(gen_train), len(val))

        # --- encode ----------------------------------------------------------------------
        synth_imgs, train_imgs, val_imgs = (load_images(d, root) for d in (synth, gen_train, val))
        synth_lat, synth_err = encode_images(model, synth_imgs, device)
        train_lat, train_err = encode_images(model, train_imgs, device)
        val_lat, val_err = encode_images(model, val_imgs, device)
        synth_labels, train_labels, val_labels = (d["label"].astype(int).to_numpy() for d in (synth, gen_train, val))

        # --- thresholds: real val only ----------------------------------------------------
        thresholds = {
            # None switches the realism check off (smoke profile only: a 1-epoch GAN makes noise)
            "recon_error": (None if q["recon_error_percentile"] is None
                            else float(np.percentile(val_err, q["recon_error_percentile"]))),
            "recon_error_percentile": q["recon_error_percentile"],
            "duplicate_ssim": q["duplicate_ssim_threshold"],
            "min_ssim_to_train": q["min_ssim_to_train"],
        }

        # --- scores ----------------------------------------------------------------------
        top_k = q["ssim_top_k"]
        max_ssim, nearest = score_against_train(synth_imgs, synth_lat, synth_labels,
                                                train_imgs, train_lat, train_labels, top_k)
        train_hashes = {array_hash(im) for im in train_imgs}
        exact = np.array([array_hash(im) in train_hashes for im in synth_imgs])
        is_duplicate = exact | (max_ssim > thresholds["duplicate_ssim"])
        reasons = decide(synth_err, max_ssim, is_duplicate, thresholds)

        scored = synth.copy()
        scored["recon_error"] = synth_err.round(6)
        scored["max_ssim_to_train"] = max_ssim.round(4)
        scored["nearest_train_image_id"] = gen_train["image_id"].to_numpy()[nearest]
        scored["is_duplicate"] = is_duplicate
        scored["reject_reason"] = reasons
        scored["quality_run_id"] = ae_run_id
        scored["quality_status"] = np.where(np.array(reasons) == "", "passed", "rejected")

        # sanity check: real val images scored the same way should mostly pass
        val_ssim, _ = score_against_train(val_imgs, val_lat, val_labels, train_imgs, train_lat, train_labels, top_k)
        val_hashes_dup = np.array([array_hash(im) in train_hashes for im in val_imgs])
        val_reasons = decide(val_err, val_ssim, val_hashes_dup | (val_ssim > thresholds["duplicate_ssim"]), thresholds)
        val_pass_rate = float(np.mean(np.array(val_reasons) == ""))

        # --- set-level report --------------------------------------------------------------
        seed = cfg["project"]["seed"]
        pairs = q["diversity_pairs"]
        per_label: dict[str, Any] = {}
        for label in LABELS:
            s, t, v = synth_labels == label, train_labels == label, val_labels == label
            stats = _label_stats(scored[s]) if s.any() else {"n": 0}
            stats["latent_frechet_distance"] = {
                "synthetic_vs_real_val": _safe_fd(synth_lat[s], val_lat[v]),
                "real_train_vs_real_val (reference)": _safe_fd(train_lat[t], val_lat[v]),
            }
            stats["mean_pairwise_ssim (lower = more diverse)"] = {
                "synthetic": round(mean_pairwise_ssim(synth_imgs[s], pairs, seed), 4) if s.sum() >= 2 else None,
                "real_train": round(mean_pairwise_ssim(train_imgs[t], pairs, seed), 4) if t.sum() >= 2 else None,
            }
            per_label[LABEL_NAMES[label]] = stats

        pass_rates = [v["pass_rate"] for v in per_label.values() if v.get("pass_rate")]
        suggested = None
        if pass_rates:
            full_subset = subsample_train_patients(real, 1.0, cfg["experiments"]["subset_seed"])
            suggested = required_samples_per_class(full_subset, cfg["experiments"]["synthetic_to_real_ratio"],
                                                   min(pass_rates))
        report = {
            "manifest": str(path),
            "source": source,
            "real_fraction": fraction,
            "autoencoder_run_id": ae_run_id,
            "autoencoder_checkpoint": str(ckpt_path),
            "generation_run_ids": generation_runs,
            "n_generator_training_images": int(len(gen_train)),
            "n_real_val_images": int(len(val)),
            "thresholds (calibrated on real val only)": thresholds,
            "real_val_sanity_pass_rate": round(val_pass_rate, 4),
            "overall": _label_stats(scored) | {
                "latent_frechet_distance": {
                    "synthetic_vs_real_val": _safe_fd(synth_lat, val_lat),
                    "real_train_vs_real_val (reference)": _safe_fd(train_lat, val_lat),
                },
            },
            "per_label": per_label,
            "suggested_gan_samples_per_class": suggested,
            "note": FID_NOTE,
        }
        with open(tracker.run_dir / "quality_report.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        tracker.add_info(source=source, manifest=str(path), autoencoder_run_id=ae_run_id,
                         thresholds=thresholds, real_val_sanity_pass_rate=round(val_pass_rate, 4))

        _save_histograms(tracker.run_dir / "figures" / "score_histograms.png", scored, val_err, val_ssim, thresholds)
        _save_example_grids(tracker, scored, synth_imgs, train_imgs, nearest)

        write_manifest(scored, path)
        for name, stats in per_label.items():
            if stats.get("n"):
                logger.info("%s: %d images, pass rate %.1f%% (rejected: recon %d, duplicate %d, low SSIM %d)",
                            name, stats["n"], 100 * stats["pass_rate"], stats["rejected_recon_error"],
                            stats["rejected_duplicate"], stats["rejected_low_ssim"])
        logger.info("Real val sanity pass rate %.1f%% (should be high). Wrote %s and %s",
                    100 * val_pass_rate, path, tracker.run_dir / "quality_report.json")
        if suggested is not None:
            logger.info("With this pass rate, Member 2 needs gan.samples_per_class >= %d", suggested)
        return scored
    finally:
        tracker.close()
