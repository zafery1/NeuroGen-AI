"""PLACEHOLDER (Member 3): train the conditional DDPM (stretch goal).

Usage:
    python scripts/train_diffusion.py [--config config.yaml] [--set key=value ...]
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.common.seed import set_seed
from neurogen.diffusion.train import train_diffusion


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = config_from_args(args)
    get_logger("neurogen.scripts", cfg["project"]["log_level"])
    set_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    train_diffusion(cfg)


if __name__ == "__main__":
    main()
