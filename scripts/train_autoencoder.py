"""Train the quality autoencoder on the real training patients of quality.real_fraction (Member 4).

Run once per data fraction, with the same fraction as the generator it will score:
    python scripts/train_autoencoder.py --set quality.real_fraction=1.0
    python scripts/train_autoencoder.py --set quality.real_fraction=0.25
    python scripts/train_autoencoder.py --profile smoke          # dummy data, 1 epoch, CPU
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.common.seed import set_seed
from neurogen.common.tracking import RunTracker
from neurogen.quality.train import run_name, train_autoencoder


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = config_from_args(args)
    set_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    tracker = RunTracker(cfg, "quality", name=run_name(cfg))
    get_logger("neurogen.scripts", cfg["project"]["log_level"], log_file=tracker.run_dir / "train.log")
    train_autoencoder(cfg, tracker=tracker)


if __name__ == "__main__":
    main()
