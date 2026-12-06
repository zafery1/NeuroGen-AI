"""Grad-CAM, implemented by hand with hooks (no external library).

Grad-CAM (Selvaraju et al. 2017) for a target class c at a conv layer with
activations A (``[K, h, w]``):

    weights_k = mean over (h, w) of  d logit_c / d A_k
    cam       = ReLU( sum_k weights_k * A_k )

The map is upsampled to the input size and scaled to [0, 1]. We hook ``layer4``,
the last conv block of ResNet18 (8×8 at 64 px with our stem).

Figures (:func:`make_gradcam_figures`) compare ``real_only`` with the best augmented
condition per fraction. "Best" is chosen on **validation F1** (mean over seeds), so the
choice never uses test results. The examples shown are test predictions that the run
already saved in ``test_predictions.csv``. This is post-hoc explanation, not model
selection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurogen.common.config import REPO_ROOT, manifest_path, resolve_path
from neurogen.common.image_io import load_grayscale, uint8_to_tensor
from neurogen.common.manifest import read_manifest

logger = logging.getLogger(__name__)


class GradCAM:
    """Grad-CAM on one layer of a model.

    Example::

        cam = GradCAM(model, model.layer4)
        maps = cam(images)            # [B, H, W] in [0, 1]
        cam.remove()
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output: torch.Tensor) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove(self) -> None:
        """Remove the hook (call when done)."""
        self._handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    def __call__(self, images: torch.Tensor, target: int | torch.Tensor | None = None) -> torch.Tensor:
        """Grad-CAM maps for a batch.

        Args:
            images: ``[B, 1, H, W]`` (or a single ``[1, H, W]`` image).
            target: Class to explain: an int, a ``[B]`` tensor, or ``None`` for the predicted class.

        Returns:
            ``[B, H, W]`` maps in ``[0, 1]`` (``[H, W]`` for a single image input).
        """
        single = images.ndim == 3
        if single:
            images = images.unsqueeze(0)
        was_training = self.model.training
        self.model.eval()
        images = images.detach().requires_grad_(True)  # ensures a graph even if layers are frozen
        with torch.enable_grad():
            logits = self.model(images)
            if target is None:
                target_t = logits.argmax(dim=1)
            elif isinstance(target, int):
                target_t = torch.full((len(images),), target, dtype=torch.long, device=logits.device)
            else:
                target_t = target.to(logits.device).long()
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, target_t[:, None]).sum().backward()
        self.model.train(was_training)

        acts, grads = self._activations.detach(), self._gradients.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(dim=1).values[:, None, None], flat.max(dim=1).values[:, None, None]
        cam = torch.where(hi - lo > 1e-8, (cam - lo) / (hi - lo + 1e-12), torch.zeros_like(cam))
        cam = cam.clamp(0, 1).cpu()
        return cam[0] if single else cam


def overlay(image: np.ndarray | torch.Tensor, cam: np.ndarray | torch.Tensor, alpha: float = 0.45) -> np.ndarray:
    """Blend a Grad-CAM map over a grayscale image.

    Args:
        image: ``[H, W]`` uint8, or a ``[1, H, W]`` / ``[H, W]`` tensor in ``[-1, 1]``.
        cam: ``[H, W]`` map in ``[0, 1]``.

    Returns:
        ``float [H, W, 3]`` RGB in ``[0, 1]``.
    """
    import matplotlib

    if isinstance(image, torch.Tensor):
        gray = ((image.detach().cpu().float().squeeze() + 1) / 2).clamp(0, 1).numpy()
    else:
        gray = np.asarray(image, dtype=float) / 255.0
    cam = cam.detach().cpu().numpy() if isinstance(cam, torch.Tensor) else np.asarray(cam)
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * np.repeat(gray[..., None], 3, axis=2) + alpha * heat, 0, 1)


# ----------------------------------------------------------------------------------------------
# Figures for the report and the dashboard
# ----------------------------------------------------------------------------------------------

def select_examples(predictions: pd.DataFrame, n: int) -> pd.DataFrame:
    """Up to ``n`` correct and ``n`` incorrect test predictions, the most confident first."""
    df = predictions.copy()
    df["confidence"] = np.where(df["pred"] == 1, df["prob_tumor"], 1 - df["prob_tumor"])
    df = df.sort_values(["confidence", "image_id"], ascending=[False, True])
    correct = df[df["correct"].astype(str).str.lower().isin(["true", "1"])].head(n).assign(kind="correct")
    wrong = df[~df["correct"].astype(str).str.lower().isin(["true", "1"])].head(n).assign(kind="incorrect")
    return pd.concat([correct, wrong], ignore_index=True)


def best_augmented_condition(results: pd.DataFrame, fraction: float) -> str | None:
    """The augmented condition with the highest mean **validation** F1 at this fraction."""
    sub = results[(results["real_fraction"] == fraction) & (results["condition"] != "real_only")]
    if sub.empty:
        return None
    return str(sub.groupby("condition")["val_f1"].mean().idxmax())


def _load_run_model(cfg: dict[str, Any], run_dir: Path, device: torch.device) -> nn.Module:
    from neurogen.classifier.model import build_classifier
    from neurogen.common.tracking import load_checkpoint

    ckpt = load_checkpoint(run_dir / "checkpoints" / "best.pt", map_location=device)
    model = build_classifier(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


def make_gradcam_figures(
    cfg: dict[str, Any], root: str | Path = REPO_ROOT, n_examples: int | None = None
) -> list[Path]:
    """For each fraction, Grad-CAM grids for ``real_only`` and the best augmented condition.

    Uses the first configured seed's runs. Writes ``<results_dir>/gradcam/f<fraction>_<condition>.png``
    and a ``gradcam/index.csv`` describing them. Returns the figure paths.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from neurogen.common.device import get_device

    results_dir = resolve_path(cfg, "results_dir", root)
    results_csv = results_dir / "experiments.csv"
    if not results_csv.is_file():
        raise FileNotFoundError(f"{results_csv} not found; run the experiments first")
    results = pd.read_csv(results_csv, keep_default_na=False, na_values=[""])
    real = read_manifest(manifest_path(cfg, "real", root=root)).set_index("image_id")
    runs_dir = resolve_path(cfg, "runs_dir", root) / "classifier"
    n = int(n_examples or cfg["classifier"].get("gradcam_examples", 4))
    device = get_device(cfg["project"]["device"])
    out_dir = results_dir / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["experiments"]["seeds"][0])

    written, index = [], []
    for fraction in sorted(results["real_fraction"].unique()):
        conditions = ["real_only", best_augmented_condition(results, fraction)]
        for condition in [c for c in conditions if c]:
            match = results[(results["condition"] == condition) & (results["real_fraction"] == fraction)
                            & (results["seed"] == seed)]
            if match.empty:
                continue
            run_id = str(match.iloc[0]["classifier_run_id"])
            run_dir = runs_dir / run_id
            pred_path = run_dir / "test_predictions.csv"
            if not pred_path.is_file():
                logger.warning("No %s for %s; skipping its Grad-CAM figure", pred_path.name, run_id)
                continue
            examples = select_examples(pd.read_csv(pred_path), n)
            if examples.empty:
                continue
            model = _load_run_model(cfg, run_dir, device)
            images = [load_grayscale(Path(root) / real.loc[i, "image_path"]) for i in examples["image_id"]]
            batch = torch.stack([uint8_to_tensor(im) for im in images]).to(device)
            with GradCAM(model, model.layer4) as cam:
                maps = cam(batch)  # explain the predicted class

            cols = len(examples)
            fig, axes = plt.subplots(2, cols, figsize=(2.1 * cols, 4.6), squeeze=False)
            for j, (img, m, (_, ex)) in enumerate(zip(images, maps, examples.iterrows())):
                axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
                axes[1, j].imshow(overlay(img, m))
                axes[0, j].set_title(f"{ex['kind']}\ntrue {int(ex['label'])} / pred {int(ex['pred'])}\n"
                                     f"p(tumor)={ex['prob_tumor']:.2f}", fontsize=7,
                                     color="green" if ex["kind"] == "correct" else "red")
                for ax in axes[:, j]:
                    ax.axis("off")
            fig.suptitle(f"Grad-CAM (layer4) — {condition}, real fraction {fraction:g}, seed {seed}", fontsize=9)
            fig.tight_layout()
            path = out_dir / f"f{fraction:g}_{condition}.png"
            fig.savefig(path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            written.append(path)
            index.append({"real_fraction": fraction, "condition": condition, "seed": seed,
                          "classifier_run_id": run_id, "figure": path.name,
                          "n_correct": int((examples["kind"] == "correct").sum()),
                          "n_incorrect": int((examples["kind"] == "incorrect").sum())})
    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    logger.info("Wrote %d Grad-CAM figures to %s", len(written), out_dir)
    return written
