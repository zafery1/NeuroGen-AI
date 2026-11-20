"""End-to-end smoke test of the pipeline on dummy data (smoke profile: CPU, 1 epoch, tiny sets).

Runs every *enabled* stage script in order with ``--profile smoke`` and reports each one as:

* OK                  - the stage ran successfully
* NOT IMPLEMENTED     - the stage is still a placeholder; later stages are skipped
* FAILED              - a real error; later stages are skipped

Exit codes:

* 0 - all required stages completed successfully
* 1 - a stage failed
* 2 - pipeline incomplete: a required component is not implemented yet

Disabled optional stages (diffusion while ``diffusion.enabled`` is false, optional
fractions while ``experiments.enable_optional_fractions`` is false) are never
scheduled, so they cannot affect the result.

Usage:
    python scripts/run_smoke_test.py            # whole pipeline
    python scripts/run_smoke_test.py --clean    # delete previous smoke outputs first

Outputs go to data/smoke/ and outputs/smoke/ (both git-ignored). Run this before
opening a PR that changes a pipeline stage.

Run-naming convention the runner relies on (see docs/data_contracts.md):
generator training runs use ``RunTracker(cfg, "gan", name=f"train_f{fraction:g}")``
and save ``checkpoints/best.pt``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from neurogen.common.config import REPO_ROOT, load_config, manifest_path, resolve_path
from neurogen.common.experiment_design import active_fractions

SCRIPTS = REPO_ROOT / "scripts"


def _latest_checkpoint(cfg: dict, component: str, fraction: float) -> Path | None:
    pattern = f"{component}_*_train_f{fraction:g}/checkpoints/best.pt"
    found = sorted((resolve_path(cfg, "runs_dir")).glob(f"{component}/{pattern}"))
    return found[-1] if found else None


def _stages(cfg: dict) -> list[tuple[str, list[str]]]:
    """(name, argv) in execution order. Argv may contain a '{ckpt:<component>:<f>}' placeholder."""
    stages: list[tuple[str, list[str]]] = [("make dummy data", ["make_dummy_data.py"])]
    generators = ["gan"] + (["diffusion"] if cfg["diffusion"]["enabled"] else [])
    for f in active_fractions(cfg):
        for gen in generators:
            stages.append((f"train {gen} f={f:g}", [f"train_{gen}.py", "--set", f"{gen}.real_fraction={f}"]))
            stages.append((f"sample {gen} f={f:g}", [f"sample_{gen}.py", "--checkpoint", f"{{ckpt:{gen}:{f}}}",
                                                     "--set", f"{gen}.real_fraction={f}"]))
        stages.append((f"train autoencoder f={f:g}", ["train_autoencoder.py", "--set", f"quality.real_fraction={f}"]))
        for gen in generators:
            stages.append((f"assess quality {gen} f={f:g}",
                           ["assess_quality.py", "--manifest", str(manifest_path(cfg, gen, fraction=f)),
                            "--set", f"quality.real_fraction={f}"]))
    stages.append(("run experiments", ["run_experiments.py"]))
    return stages


def _run_stage(cfg: dict, argv: list[str]) -> str:
    """Run one stage script; return "OK", "NOT IMPLEMENTED ..." or "FAILED ..."."""
    resolved = []
    for arg in argv:
        if arg.startswith("{ckpt:"):
            gen, frac = arg.strip("{}").split(":")[1:]
            ckpt = _latest_checkpoint(cfg, gen, float(frac))
            if ckpt is None:
                return "FAILED (training stage produced no checkpoints/best.pt)"
            arg = str(ckpt)
        resolved.append(arg)

    cmd = [sys.executable, str(SCRIPTS / resolved[0]), *resolved[1:]]
    if resolved[0] != "make_dummy_data.py":  # make_dummy_data always uses the smoke profile
        cmd += ["--profile", "smoke"]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if proc.returncode == 0:
        return "OK"
    if "NotImplementedError" in proc.stderr:
        return "NOT IMPLEMENTED (later stages skipped)"
    print(proc.stderr[-3000:], file=sys.stderr)
    return "FAILED"


EXIT_OK, EXIT_FAILED, EXIT_INCOMPLETE = 0, 1, 2


def run_pipeline(stages: list[tuple[str, list[str]]], run_stage: Callable[[list[str]], str]) -> list[tuple[str, str]]:
    """Run stages in order until one does not return "OK" (later stages depend on it)."""
    results: list[tuple[str, str]] = []
    for name, argv in stages:
        status = run_stage(argv)
        results.append((name, status))
        if status != "OK":
            break
    return results


def exit_code(results: list[tuple[str, str]], n_stages: int) -> int:
    """0 if every scheduled stage is OK, 1 if any failed, 2 if stopped at a placeholder."""
    statuses = [status for _, status in results]
    if any(s.startswith("FAILED") for s in statuses):
        return EXIT_FAILED
    if any(s.startswith("NOT IMPLEMENTED") for s in statuses) or len(results) < n_stages:
        return EXIT_INCOMPLETE
    return EXIT_OK


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", action="store_true", help="Delete data/smoke and outputs/smoke first")
    args = parser.parse_args()
    cfg = load_config(profile="smoke")

    if args.clean:
        for d in (REPO_ROOT / "data" / "smoke", REPO_ROOT / "outputs" / "smoke"):
            shutil.rmtree(d, ignore_errors=True)

    stages = _stages(cfg)
    results = run_pipeline(stages, lambda argv: _run_stage(cfg, argv))

    width = max(len(n) for n, _ in stages)
    print("\nSmoke test (profile=smoke):")
    for name, status in results:
        print(f"  {name:<{width}}  {status}")
    skipped = len(stages) - len(results)
    if skipped:
        print(f"  ... {skipped} later stage(s) not run")
    code = exit_code(results, len(stages))
    print({EXIT_OK: "\nResult: all stages OK (exit 0)",
           EXIT_FAILED: "\nResult: a stage FAILED (exit 1)",
           EXIT_INCOMPLETE: "\nResult: pipeline incomplete, a required component is not implemented (exit 2)"}[code])
    return code


if __name__ == "__main__":
    sys.exit(main())
