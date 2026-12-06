"""Run the full classification experiment grid.

Usage:
    python scripts/run_experiments.py [--config config.yaml] [--set key=value ...]
    python scripts/run_experiments.py --dry-run          # check every input + provenance, train nothing
    python scripts/run_experiments.py --analyze-only     # rebuild tables, plots and Grad-CAM from results
    python scripts/run_experiments.py --set experiments.conditions=[real_only]   # before any synthetic manifests exist

The grid is resumable: runs already in results/<size>/experiments.csv are skipped.
"""

from __future__ import annotations

import argparse

from neurogen.common.config import add_config_args, config_from_args, resolve_path
from neurogen.common.logging_utils import get_logger
from neurogen.classifier.experiments import results_path, run_experiments, write_position_baseline


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__,
                                                     formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--dry-run", action="store_true", help="Pre-flight only: plan every run, train nothing")
    parser.add_argument("--analyze-only", action="store_true", help="Only rebuild analysis and Grad-CAM figures")
    args = parser.parse_args()
    cfg = config_from_args(args)
    results_dir = resolve_path(cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("neurogen", cfg["project"]["log_level"], log_file=results_dir / "run_experiments.log")

    if args.analyze_only:
        from neurogen.classifier.analysis import analyze
        from neurogen.classifier.gradcam import make_gradcam_figures

        write_position_baseline(cfg)
        analyze(results_path(cfg))
        make_gradcam_figures(cfg)
        return

    results = run_experiments(cfg, dry_run=args.dry_run)
    log.info("%s: %d rows", "Planned" if args.dry_run else "Results", len(results))


if __name__ == "__main__":
    main()
