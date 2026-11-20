"""Exit codes of scripts/run_smoke_test.py: 0 = all OK, 1 = a stage failed, 2 = not implemented yet."""

import importlib.util
import sys

import pytest

from neurogen.common.config import REPO_ROOT, load_config

_spec = importlib.util.spec_from_file_location("run_smoke_test", REPO_ROOT / "scripts" / "run_smoke_test.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

STAGES = [("a", ["a.py"]), ("b", ["b.py"]), ("c", ["c.py"])]


def _fake(statuses: dict[str, str], calls: list[str]):
    def run_stage(argv):
        calls.append(argv[0])
        return statuses.get(argv[0], "OK")
    return run_stage


@pytest.mark.parametrize(
    "statuses, expected_code, expected_calls",
    [
        ({}, 0, ["a.py", "b.py", "c.py"]),
        ({"b.py": "FAILED"}, 1, ["a.py", "b.py"]),
        ({"b.py": "NOT IMPLEMENTED (later stages skipped)"}, 2, ["a.py", "b.py"]),
        ({"a.py": "FAILED (training stage produced no checkpoints/best.pt)"}, 1, ["a.py"]),
    ],
)
def test_pipeline_stops_at_first_problem_and_exit_code(statuses, expected_code, expected_calls):
    calls: list[str] = []
    results = runner.run_pipeline(STAGES, _fake(statuses, calls))
    assert calls == expected_calls
    assert runner.exit_code(results, len(STAGES)) == expected_code


def test_incomplete_run_is_never_success():
    assert runner.exit_code([("a", "OK")], n_stages=3) == runner.EXIT_INCOMPLETE


@pytest.mark.parametrize(
    "statuses, code", [({}, 0), ({"b.py": "FAILED"}, 1), ({"c.py": "NOT IMPLEMENTED (x)"}, 2)]
)
def test_main_returns_exit_code(monkeypatch, capsys, statuses, code):
    monkeypatch.setattr(runner, "_stages", lambda cfg: STAGES)
    monkeypatch.setattr(runner, "_run_stage", lambda cfg, argv: statuses.get(argv[0], "OK"))
    monkeypatch.setattr(sys, "argv", ["run_smoke_test.py"])
    assert runner.main() == code
    assert f"(exit {code})" in capsys.readouterr().out


def test_disabled_optional_stages_are_not_scheduled():
    default = [name for name, _ in runner._stages(load_config(profile="smoke"))]
    assert not any("diffusion" in n for n in default)
    assert not any("f=0.1" in n or "f=0.5" in n for n in default)
    assert default[-1] == "run experiments"

    enabled = [name for name, _ in runner._stages(
        load_config(profile="smoke", overrides=["diffusion.enabled=true"]))]
    assert any("train diffusion" in n for n in enabled)
