"""Standard CSV manifest: the single interface between all components.

Every image set in the project (real, traditionally augmented, GAN, diffusion)
is described by a CSV with exactly these columns:

==================  =====  ============================================================
column              type   meaning
==================  =====  ============================================================
image_id            str    unique across ALL manifests (e.g. ``real_000123``, ``gan_<run>_000045``)
image_path          str    path relative to the repo root (or to ``root``) of a grayscale PNG
label               int    0 = non-tumor, 1 = tumor
source              str    real | traditional_aug | gan | diffusion
split               str    train | val | test  (non-real sources: always train)
patient_id          str    real/traditional_aug: patient identifier (required);
                           gan/diffusion: empty
generation_run_id   str    gan/diffusion: run id of the sampling run (required);
                           real/traditional_aug: empty
quality_status      str    real/traditional_aug: not_applicable;
                           gan/diffusion: pending | passed | rejected
==================  =====  ============================================================

Member 4 may append extra score columns (e.g. ``recon_error``); extra columns
are allowed and preserved, but the eight standard columns must always exist.

Leakage rules enforced by :func:`validate_manifest`:

* a real patient appears in exactly one split;
* synthetic and traditionally augmented images are only in ``train``;
* traditionally augmented images only derive from training patients;
* image paths are relative and never escape the data root (no ``..``).

Pixel-identical images in different splits (a common problem in public MRI
datasets) are detected by :func:`find_cross_split_duplicates`, which needs the
image files and is therefore run separately (``check_manifest.py --check-duplicates``).
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Iterable

import pandas as pd

from neurogen.common.image_io import pixel_hash

MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "image_path",
    "label",
    "source",
    "split",
    "patient_id",
    "generation_run_id",
    "quality_status",
)
LABELS: tuple[int, ...] = (0, 1)
LABEL_NAMES: dict[int, str] = {0: "non_tumor", 1: "tumor"}
SPLITS: tuple[str, ...] = ("train", "val", "test")
SOURCES: tuple[str, ...] = ("real", "traditional_aug", "gan", "diffusion")
SYNTHETIC_SOURCES: tuple[str, ...] = ("gan", "diffusion")
QUALITY_STATUSES: tuple[str, ...] = ("not_applicable", "pending", "passed", "rejected")

_STRING_COLUMNS = [c for c in MANIFEST_COLUMNS if c != "label"]


class ManifestValidationError(ValueError):
    """Raised when a manifest violates the schema or the leakage rules."""


def empty_manifest() -> pd.DataFrame:
    """An empty DataFrame with the standard columns."""
    return pd.DataFrame({c: pd.Series(dtype="int64" if c == "label" else "object") for c in MANIFEST_COLUMNS})


def _is_unsafe_path(path: str) -> bool:
    """True for absolute paths, Windows drive paths, or paths containing '..'."""
    normalized = path.replace("\\", "/")
    return normalized.startswith("/") or ":" in normalized or ".." in PurePosixPath(normalized).parts


def _collect_errors(df: pd.DataFrame, root: Path | None, check_files: bool) -> list[str]:
    errors: list[str] = []

    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df.empty:
        return errors

    for col in ("image_id", "image_path", "source", "split"):
        blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if blank.any():
            errors.append(f"{col}: {int(blank.sum())} empty value(s)")

    paths = df["image_path"].astype(str)
    unsafe = paths.map(_is_unsafe_path)
    if unsafe.any():
        errors.append(
            f"image_path: {int(unsafe.sum())} path(s) are absolute or contain '..', "
            f"e.g. {paths[unsafe].tolist()[:3]}; use paths relative to the repo root"
        )

    pid_str = df["patient_id"].fillna("").astype(str)
    padded = pid_str != pid_str.str.strip()
    if padded.any():
        errors.append(f"patient_id: {int(padded.sum())} value(s) have leading/trailing whitespace")

    dup_ids = df["image_id"][df["image_id"].duplicated()].unique()
    if len(dup_ids):
        errors.append(f"image_id: {len(dup_ids)} duplicate(s), e.g. {list(dup_ids[:3])}")
    dup_paths = df["image_path"][df["image_path"].duplicated()].unique()
    if len(dup_paths):
        errors.append(f"image_path: {len(dup_paths)} duplicate(s), e.g. {list(dup_paths[:3])}")

    labels = pd.to_numeric(df["label"], errors="coerce")
    bad_labels = ~labels.isin(LABELS)
    if bad_labels.any():
        errors.append(f"label: values must be 0 or 1, found {sorted(df['label'][bad_labels].astype(str).unique())}")

    for col, allowed in (("source", SOURCES), ("split", SPLITS), ("quality_status", QUALITY_STATUSES)):
        bad = ~df[col].isin(allowed)
        if bad.any():
            errors.append(f"{col}: invalid values {sorted(df[col][bad].astype(str).unique())}, allowed {allowed}")

    is_real = df["source"] == "real"
    is_aug = df["source"] == "traditional_aug"
    is_synth = df["source"].isin(SYNTHETIC_SOURCES)
    has_patient = df["patient_id"].fillna("").astype(str).str.strip() != ""
    has_run = df["generation_run_id"].fillna("").astype(str).str.strip() != ""

    # Source-specific rules
    if ((is_real | is_aug) & ~has_patient).any():
        errors.append("patient_id: required for real and traditional_aug rows")
    if (is_synth & has_patient).any():
        errors.append("patient_id: must be empty for gan/diffusion rows")
    if (is_synth & ~has_run).any():
        errors.append("generation_run_id: required for gan/diffusion rows")
    if ((is_real | is_aug) & has_run).any():
        errors.append("generation_run_id: must be empty for real and traditional_aug rows")
    if ((is_real | is_aug) & (df["quality_status"] != "not_applicable")).any():
        errors.append("quality_status: must be 'not_applicable' for real and traditional_aug rows")
    if (is_synth & (df["quality_status"] == "not_applicable")).any():
        errors.append("quality_status: gan/diffusion rows must be pending, passed or rejected")

    # Leakage rules
    if ((~is_real) & (df["split"] != "train")).any():
        errors.append("split: synthetic and traditional_aug images may only be in 'train'")

    real = df[is_real]
    splits_per_patient = real.groupby("patient_id")["split"].nunique()
    leaking = splits_per_patient[splits_per_patient > 1]
    if len(leaking):
        errors.append(
            f"patient leakage: {len(leaking)} patient(s) appear in more than one split, "
            f"e.g. {list(leaking.index[:3])}"
        )
    if is_aug.any() and is_real.any():
        train_patients = set(real.loc[real["split"] == "train", "patient_id"])
        foreign = set(df.loc[is_aug, "patient_id"]) - train_patients
        if foreign:
            errors.append(
                f"traditional_aug: derived from non-training patients {sorted(foreign)[:3]} (val/test leakage)"
            )

    if check_files:
        base = Path(root) if root is not None else Path.cwd()
        missing_files = [p for p in df["image_path"] if not (base / p).is_file()]
        if missing_files:
            errors.append(f"image_path: {len(missing_files)} file(s) not found, e.g. {missing_files[:3]}")

    return errors


def validate_manifest(df: pd.DataFrame, root: str | Path | None = None, check_files: bool = False) -> None:
    """Validate schema and leakage rules; raise with *all* problems found.

    Args:
        df: Manifest DataFrame.
        root: Directory that ``image_path`` is relative to (used when ``check_files``).
        check_files: Also verify every image file exists (slower).

    Raises:
        ManifestValidationError: listing every violated rule.
    """
    errors = _collect_errors(df, Path(root) if root is not None else None, check_files)
    if errors:
        raise ManifestValidationError("Invalid manifest:\n  - " + "\n  - ".join(errors))


def read_manifest(
    path: str | Path,
    validate: bool = True,
    root: str | Path | None = None,
    check_files: bool = False,
) -> pd.DataFrame:
    """Read a manifest CSV with correct dtypes (empty strings stay empty, labels are int)."""
    df = pd.read_csv(path, dtype={c: str for c in _STRING_COLUMNS}, keep_default_na=False)
    if validate:
        validate_manifest(df, root=root, check_files=check_files)
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
    return df


def write_manifest(df: pd.DataFrame, path: str | Path, validate: bool = True) -> Path:
    """Validate and write a manifest; standard columns first, extra columns after."""
    if validate:
        validate_manifest(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = [c for c in df.columns if c not in MANIFEST_COLUMNS]
    df[list(MANIFEST_COLUMNS) + extra].to_csv(path, index=False)
    return path


def combine_manifests(frames: Iterable[pd.DataFrame], validate: bool = True) -> pd.DataFrame:
    """Concatenate manifests (e.g. real + synthetic) and validate the result."""
    combined = pd.concat(list(frames), ignore_index=True)
    for col in _STRING_COLUMNS:
        combined[col] = combined[col].fillna("")
    if validate:
        validate_manifest(combined)
    return combined


def select_rows(
    df: pd.DataFrame,
    splits: Iterable[str] | None = None,
    sources: Iterable[str] | None = None,
    require_quality_passed: bool = False,
) -> pd.DataFrame:
    """Filter a manifest by split / source; optionally drop synthetic rows that did not pass QA."""
    mask = pd.Series(True, index=df.index)
    if splits is not None:
        mask &= df["split"].isin(list(splits))
    if sources is not None:
        mask &= df["source"].isin(list(sources))
    if require_quality_passed:
        mask &= ~df["source"].isin(SYNTHETIC_SOURCES) | (df["quality_status"] == "passed")
    return df[mask].reset_index(drop=True)


def assert_generative_training_set(df: pd.DataFrame) -> None:
    """Guard for Members 2–4: generative/QA models may only train on REAL TRAIN images.

    Call this on the manifest you are about to train on.

    Raises:
        ManifestValidationError: if any row is not ``source == "real"`` and ``split == "train"``.
    """
    bad = df[(df["source"] != "real") | (df["split"] != "train")]
    if len(bad):
        counts = bad.groupby(["source", "split"]).size().to_dict()
        raise ManifestValidationError(
            f"Generative models must train on real training images only; found disallowed rows: {counts}"
        )
    if df.empty:
        raise ManifestValidationError("Training manifest is empty")


def find_cross_split_duplicates(df: pd.DataFrame, root: str | Path) -> pd.DataFrame:
    """Find pixel-identical images that appear in more than one split.

    A synthetic (train) image identical to a real val/test image is reported too.
    Near-duplicates (resized / re-encoded copies) are NOT detected here; that is
    Member 1's preprocessing responsibility (see docs/member1_data.md).

    Returns:
        Rows involved in a cross-split duplicate group, with a ``pixel_hash`` column
        (empty DataFrame if there are none).
    """
    base = Path(root)
    hashes = df["image_path"].map(lambda p: pixel_hash(base / p))
    out = df.assign(pixel_hash=hashes)
    n_splits = out.groupby("pixel_hash")["split"].transform("nunique")
    return out[n_splits > 1].sort_values(["pixel_hash", "split"]).reset_index(drop=True)


def assert_no_cross_split_duplicates(df: pd.DataFrame, root: str | Path) -> None:
    """Raise :class:`ManifestValidationError` if any image appears (pixel-identical) in two splits."""
    dups = find_cross_split_duplicates(df, root)
    if len(dups):
        groups = dups.groupby("pixel_hash")["image_id"].apply(list).tolist()
        raise ManifestValidationError(
            f"{len(groups)} image(s) appear pixel-identical in more than one split, e.g. {groups[:3]}"
        )
