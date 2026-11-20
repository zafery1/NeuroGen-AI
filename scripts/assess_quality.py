"""PLACEHOLDER (Member 4): score and filter a synthetic manifest.

Usage:
    python scripts/assess_quality.py --manifest data/manifests/64/synthetic_gan_f1.csv
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.quality.filter import assess_and_filter


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    cfg = config_from_args(args)
    get_logger("neurogen.scripts", cfg["project"]["log_level"])
    assess_and_filter(cfg, args.manifest)


if __name__ == "__main__":
    main()
