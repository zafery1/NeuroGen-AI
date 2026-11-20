"""PLACEHOLDER (Member 3): write synthetic images and synthetic_diffusion_f<fraction>.csv from a checkpoint.

Usage:
    python scripts/sample_diffusion.py --checkpoint outputs/runs/diffusion/<run_id>/checkpoints/best.pt
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.diffusion.sample import sample_to_manifest


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = config_from_args(args)
    get_logger("neurogen.scripts", cfg["project"]["log_level"])
    sample_to_manifest(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
