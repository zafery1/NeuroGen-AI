"""Score and filter a synthetic manifest (Member 4).

quality.real_fraction must equal the generator's fraction; the autoencoder of that
fraction must be trained first (scripts/train_autoencoder.py).

Usage:
    python scripts/assess_quality.py --manifest data/manifests/64/synthetic_gan_f1.csv
    python scripts/assess_quality.py --manifest data/manifests/64/synthetic_gan_f0.25.csv --set quality.real_fraction=0.25
    python scripts/assess_quality.py --manifest ... --autoencoder outputs/runs/quality/<run_id>/checkpoints/best.pt
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args
from neurogen.common.logging_utils import get_logger
from neurogen.common.seed import set_seed
from neurogen.common.tracking import RunTracker
from neurogen.quality.filter import assess_and_filter, run_name


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--autoencoder", default=None,
                        help="autoencoder best.pt (default: latest quality_*_train_f<fraction> run)")
    args = parser.parse_args()
    cfg = config_from_args(args)
    set_seed(cfg["project"]["seed"], cfg["project"]["deterministic"])
    tracker = RunTracker(cfg, "quality", name=run_name(cfg))
    get_logger("neurogen.scripts", cfg["project"]["log_level"], log_file=tracker.run_dir / "train.log")
    assess_and_filter(cfg, args.manifest, tracker=tracker, autoencoder_checkpoint=args.autoencoder)


if __name__ == "__main__":
    main()
