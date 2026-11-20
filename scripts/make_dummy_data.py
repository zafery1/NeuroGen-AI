"""Create a tiny fake dataset (NOT real MRI) at the smoke-profile paths.

Images go to the smoke ``processed_dir`` and the manifest to the smoke
``manifest_dir``/real.csv, so the whole pipeline can run on them with
``--profile smoke``. The smoke profile is always applied: dummy data can never
land in the real data folders.

Usage:
    python scripts/make_dummy_data.py
    python scripts/make_dummy_data.py --set project.image_size=128
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, load_config, manifest_path
from neurogen.common.dummy_data import make_smoke_dataset
from neurogen.common.logging_utils import get_logger
from neurogen.common.splits import split_summary


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--n-patients", type=int, default=40)
    parser.add_argument("--images-per-patient", type=int, default=5)
    args = parser.parse_args()
    if args.profile not in (None, "smoke"):
        parser.error("make_dummy_data.py only supports the smoke profile")
    cfg = load_config(args.config, args.overrides, profile="smoke")
    log = get_logger("neurogen.scripts.dummy", cfg["project"]["log_level"])

    df = make_smoke_dataset(cfg, n_patients=args.n_patients, images_per_patient=args.images_per_patient)
    log.info("Wrote %d dummy images; manifest: %s", len(df), manifest_path(cfg, "real"))
    log.info("Split summary:\n%s", split_summary(df).to_string())


if __name__ == "__main__":
    main()
