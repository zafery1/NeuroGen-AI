"""The experimental protocol, shared so every member implements the same design.

* :func:`experiment_grid` decides which (condition, real_fraction, seed) runs are
  active: 24 by default, 36 when ``diffusion.enabled``, more when optional fractions
  are enabled.
* :func:`added_image_counts` and :func:`sample_added_rows` guarantee that all
  augmentation conditions (traditional, GAN, GAN filtered, diffusion...) add the
  **same number of images with the same class distribution** for a given real subset.
  Only the *kind* of added image differs between conditions.

Protocol for one run (condition, fraction, seed):

1. ``real = subsample_train_patients(real_manifest, fraction, experiments.subset_seed)``.
   Identical for every condition and seed.
2. ``counts = added_image_counts(real, experiments.synthetic_to_real_ratio)``.
3. Added images, depending on the condition:

   * ``real_only``: none.
   * ``real_traditional_aug``: ``sample_added_rows(real, counts, seed)`` gives real images
     that are added a second time **with** ``build_train_transform`` applied. The original
     real images stay un-augmented, exactly as in every other condition.
   * ``real_gan`` / ``real_diffusion``: ``sample_added_rows(pool, counts, seed)`` where
     ``pool = load_condition_pool(cfg, condition, fraction)`` (all synthetic rows).
   * ``*_filtered``: the same, but ``load_condition_pool`` returns only ``passed`` rows of the
     same generator run, and the counts are the same as the unfiltered condition.
     A missing or unscored manifest raises :class:`MissingManifestError` with the fix.

4. Val and test sets: the full real val and test splits, unchanged across all runs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from neurogen.common.config import REPO_ROOT, manifest_path
from neurogen.common.manifest import LABELS, read_manifest, select_rows

CORE_CONDITIONS = ("real_only", "real_traditional_aug", "real_gan", "real_gan_filtered")
DIFFUSION_CONDITIONS = ("real_diffusion", "real_diffusion_filtered")

# condition -> (source of added images, require quality_status == "passed")
CONDITION_SOURCES: dict[str, tuple[str | None, bool]] = {
    "real_only": (None, False),
    "real_traditional_aug": ("traditional_aug", False),
    "real_gan": ("gan", False),
    "real_gan_filtered": ("gan", True),
    "real_diffusion": ("diffusion", False),
    "real_diffusion_filtered": ("diffusion", True),
}


class InsufficientImagesError(ValueError):
    """The pool cannot supply the requested number of added images for some class."""


class MissingManifestError(FileNotFoundError):
    """A synthetic manifest required by an enabled condition does not exist (or is not scored yet)."""


# How to produce each source's manifest, for actionable error messages.
_PRODUCED_BY = {
    "gan": ("Member 2", "python scripts/train_gan.py --set gan.real_fraction={f}  then  "
                        "python scripts/sample_gan.py --checkpoint <best.pt> --set gan.real_fraction={f}"),
    "diffusion": ("Member 3", "python scripts/train_diffusion.py --set diffusion.real_fraction={f}  then  "
                              "python scripts/sample_diffusion.py --checkpoint <best.pt> "
                              "--set diffusion.real_fraction={f}"),
}


def active_fractions(cfg: dict[str, Any]) -> list[float]:
    """Core fractions, plus the optional ones (e.g. 0.1, 0.5) when enabled. Sorted and unique."""
    exp = cfg["experiments"]
    fractions = list(exp["real_fractions"])
    if exp.get("enable_optional_fractions", False):
        fractions += list(exp.get("optional_real_fractions", []))
    return sorted({float(f) for f in fractions})


def active_conditions(cfg: dict[str, Any]) -> list[str]:
    """Core conditions, plus the diffusion conditions only when ``diffusion.enabled`` is true."""
    exp = cfg["experiments"]
    conditions = list(exp["conditions"])
    if cfg.get("diffusion", {}).get("enabled", False):
        conditions += list(exp.get("optional_conditions", []))
    unknown = [c for c in conditions if c not in CONDITION_SOURCES]
    if unknown:
        raise ValueError(f"Unknown experiment condition(s): {unknown}")
    return conditions


def experiment_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """All classifier runs as dicts ``{"condition", "real_fraction", "seed"}`` in a fixed order."""
    return [
        {"condition": c, "real_fraction": f, "seed": int(s)}
        for f in active_fractions(cfg)
        for c in active_conditions(cfg)
        for s in cfg["experiments"]["seeds"]
    ]


def added_image_counts(real_subset: pd.DataFrame, ratio: float) -> dict[int, int]:
    """Images to add per label: ``round(ratio * real images of that label)``.

    The added images therefore follow the real training class distribution, so
    every augmentation condition changes only the *kind* of image, not the class balance.
    """
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    per_label = real_subset["label"].astype(int).value_counts()
    return {lab: int(round(ratio * int(per_label.get(lab, 0)))) for lab in LABELS}


def required_samples_per_class(
    real_subset: pd.DataFrame, ratio: float, expected_pass_rate: float = 0.5
) -> int:
    """Synthetic images per label to generate so that the FILTERED pool can still match.

    ``ceil(max added images per label / expected_pass_rate)``. Member 2 sets
    ``gan.samples_per_class`` to at least this value (computed on the 100% subset).
    """
    if not 0 < expected_pass_rate <= 1:
        raise ValueError(f"expected_pass_rate must be in (0, 1], got {expected_pass_rate}")
    return math.ceil(max(added_image_counts(real_subset, ratio).values()) / expected_pass_rate)


def load_condition_pool(
    cfg: dict[str, Any], condition: str, fraction: float, root: str | Path = REPO_ROOT
) -> pd.DataFrame | None:
    """Load the synthetic rows a condition may draw added images from.

    Returns ``None`` for conditions without synthetic images (``real_only``,
    ``real_traditional_aug``). For filtered conditions only ``passed`` rows are returned.

    Raises:
        MissingManifestError: the manifest for this condition and fraction does not exist,
            or (filtered conditions) it has not been quality-assessed yet. The message says
            which file is expected and which command produces it.
    """
    source, needs_qa = CONDITION_SOURCES[condition]
    if source in (None, "traditional_aug"):
        return None
    path = manifest_path(cfg, source, fraction=fraction, root=root)
    if not path.is_file():
        owner, command = _PRODUCED_BY[source]
        hint = (" Or disable the diffusion conditions with diffusion.enabled: false."
                if source == "diffusion" else "")
        raise MissingManifestError(
            f"Condition {condition!r} at real_fraction={fraction:g} needs {path}, which does not exist. "
            f"It is produced by {owner}: {command.format(f=f'{fraction:g}')}.{hint}"
        )
    pool = read_manifest(path)
    pool = pool[pool["source"] == source]
    if needs_qa:
        if (pool["quality_status"] == "pending").any():
            raise MissingManifestError(
                f"Condition {condition!r} at real_fraction={fraction:g} needs quality-assessed images, but "
                f"{path} still has 'pending' rows. Run (Member 4): python scripts/assess_quality.py "
                f"--manifest {path} --set quality.real_fraction={fraction:g}"
            )
        pool = select_rows(pool, require_quality_passed=True)
    return pool.reset_index(drop=True)


def sample_added_rows(pool: pd.DataFrame, counts: dict[int, int], seed: int) -> pd.DataFrame:
    """Draw exactly ``counts[label]`` rows per label from ``pool``, without replacement.

    Deterministic for a given pool content and seed, regardless of the pool's row order.

    Raises:
        InsufficientImagesError: if a label has fewer rows than requested. For filtered
            conditions this means more synthetic images must be generated
            (``gan.samples_per_class``). Never silently use fewer images: that would
            break count matching between conditions.
    """
    parts = []
    for label, n in sorted(counts.items()):
        candidates = pool[pool["label"].astype(int) == label].sort_values("image_id")
        if len(candidates) < n:
            raise InsufficientImagesError(
                f"label {label}: need {n} added images but the pool has only {len(candidates)}"
            )
        parts.append(candidates.sample(n=n, random_state=seed + 1000 * label))
    return pd.concat(parts).sort_values("image_id").reset_index(drop=True)
