"""Write synthetic images and synthetic_gan_f<fraction>.csv from a trained GAN checkpoint (Member 2).

Usage:
    python scripts/sample_gan.py --checkpoint outputs/runs/gan/<run_id>/checkpoints/best.pt
    python scripts/sample_gan.py --checkpoint <...train_f0.25...>/checkpoints/best.pt --set gan.real_fraction=0.25

gan.real_fraction and project.image_size must match the checkpoint's training run.
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.common.seed import set_seed
from neurogen.common.tracking import RunTracker
from neurogen.gan.sample import sample_to_manifest


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = config_from_args(args)
    set_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    tracker = RunTracker(cfg, "gan", name="sample")
    get_logger("neurogen.scripts", cfg["project"]["log_level"], log_file=tracker.run_dir / "train.log")
    sample_to_manifest(cfg, args.checkpoint, tracker=tracker)


if __name__ == "__main__":
    main()
