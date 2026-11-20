"""PLACEHOLDER (Member 4): train the quality autoencoder (one per real fraction).

Usage:
    python scripts/train_autoencoder.py [--config config.yaml] [--set key=value ...]
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.common.seed import set_seed
from neurogen.quality.train import train_autoencoder


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = config_from_args(args)
    get_logger("neurogen.scripts", cfg["project"]["log_level"])
    set_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    train_autoencoder(cfg)


if __name__ == "__main__":
    main()
