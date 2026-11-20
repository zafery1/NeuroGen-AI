"""Validate one or more manifests (schema + leakage rules) and print a split summary.

Usage:
    python scripts/check_manifest.py data/manifests/64/real.csv [more.csv ...] [--root DIR]
                                     [--check-files] [--check-duplicates]
Multiple manifests are combined first, so cross-manifest problems (duplicate ids,
augmented images from val/test patients) are caught too.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neurogen.common.config import REPO_ROOT
from neurogen.common.manifest import (
    ManifestValidationError,
    assert_no_cross_split_duplicates,
    combine_manifests,
    read_manifest,
    validate_manifest,
)
from neurogen.common.splits import split_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Directory image paths are relative to")
    parser.add_argument("--check-files", action="store_true", help="Also check that every image file exists")
    parser.add_argument(
        "--check-duplicates", action="store_true", help="Also fail on pixel-identical images in different splits"
    )
    args = parser.parse_args()
    try:
        frames = [read_manifest(p, validate=False) for p in args.manifests]
        df = combine_manifests(frames, validate=False)
        validate_manifest(df, root=args.root, check_files=args.check_files or args.check_duplicates)
        if args.check_duplicates:
            assert_no_cross_split_duplicates(df, args.root)
    except ManifestValidationError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"OK: {len(df)} rows")
    print(df.groupby(["source", "split", "quality_status"]).size().to_string())
    real = df[df["source"] == "real"]
    if len(real):
        print("\nReal images:\n" + split_summary(real).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
