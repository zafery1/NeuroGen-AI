"""Create a tiny fake dataset (NOT real MRI) so every member can develop before real data exists.

Usage:
    python scripts/make_dummy_data.py                       # 64x64 -> data/dummy/64
    python scripts/make_dummy_data.py --set project.image_size=128
"""

from __future__ import annotations

import argparse

from neurogen.common.config import REPO_ROOT, add_config_args, config_from_args
from neurogen.common.dummy_data import make_dummy_dataset
from neurogen.common.logging_utils import get_logger
from neurogen.common.splits import split_summary


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--n-patients", type=int, default=40)
    parser.add_argument("--images-per-patient", type=int, default=5)
    args = parser.parse_args()
    cfg = config_from_args(args)
    log = get_logger("neurogen.scripts.dummy", cfg["project"]["log_level"])

    size = cfg["project"]["image_size"]
    out_dir = REPO_ROOT / "data" / "dummy" / str(size)
    df = make_dummy_dataset(
        out_dir,
        image_size=size,
        n_patients=args.n_patients,
        images_per_patient=args.images_per_patient,
        seed=cfg["project"]["seed"],
        ratios=cfg["data"]["split_ratios"],
    )
    log.info("Wrote %d dummy images and manifest to %s", len(df), out_dir)
    log.info("Split summary:\n%s", split_summary(df).to_string())


if __name__ == "__main__":
    main()
