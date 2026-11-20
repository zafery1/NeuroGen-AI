import csv
import json

import pytest
import torch
import yaml

from neurogen.common.tracking import RunTracker, load_checkpoint


@pytest.mark.parametrize("use_tb", [False, True])
def test_run_directory_layout(cfg, use_tb):
    tracker = RunTracker(cfg, "gan", name="smoke", use_tensorboard=use_tb)
    run = tracker.run_dir
    assert run.parent.name == "gan" and tracker.run_id.startswith("gan_") and tracker.run_id.endswith("_seed42_smoke")
    for sub in ("checkpoints", "samples"):
        assert (run / sub).is_dir()
    assert yaml.safe_load((run / "config.yaml").read_text()) == cfg

    tracker.log_metrics({"loss_g": 1.5, "loss_d": 0.5}, step=3)
    tracker.log_metrics({"f1": 0.8}, step=3, split="val")
    tracker.add_info(device="cpu")
    tracker.close()

    with open(run / "metrics.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert [(r["split"], r["name"], float(r["value"])) for r in rows] == [
        ("train", "loss_g", 1.5),
        ("train", "loss_d", 0.5),
        ("val", "f1", 0.8),
    ]
    info = json.loads((run / "run_info.json").read_text())
    assert info["run_id"] == tracker.run_id and info["notes"]["device"] == "cpu" and info["end_time"]
    assert (run / "tensorboard").is_dir() == use_tb
    if use_tb:
        assert any((run / "tensorboard").iterdir())


def test_unique_run_dirs_within_same_second(cfg):
    a = RunTracker(cfg, "classifier", use_tensorboard=False)
    b = RunTracker(cfg, "classifier", use_tensorboard=False)
    assert a.run_dir != b.run_dir and b.run_id == b.run_dir.name


def test_invalid_component(cfg):
    with pytest.raises(ValueError):
        RunTracker(cfg, "vae", use_tensorboard=False)


def test_save_samples(cfg):
    tracker = RunTracker(cfg, "diffusion", use_tensorboard=True)
    path = tracker.save_samples(torch.rand(8, 1, 64, 64) * 2 - 1, step=10)
    tracker.close()
    assert path.exists() and path.name == "samples_step_0000010.png"


def test_checkpoint_roundtrip(cfg):
    tracker = RunTracker(cfg, "gan", use_tensorboard=False)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(model.parameters())
    model(torch.randn(3, 4)).sum().backward()
    opt.step()
    path = tracker.save_checkpoint(
        {"generator": model.state_dict()}, epoch=5, step=100,
        optimizer_state={"generator": opt.state_dict()}, name="best", extra={"val_metric": 0.5},
    )
    ckpt = load_checkpoint(path)
    assert ckpt["epoch"] == 5 and ckpt["step"] == 100 and ckpt["run_id"] == tracker.run_id
    assert ckpt["config"]["project"]["seed"] == 42 and ckpt["extra"]["val_metric"] == 0.5
    restored = torch.nn.Linear(4, 2)
    restored.load_state_dict(ckpt["model_state"]["generator"])
    assert torch.equal(restored.weight, model.weight)
    torch.optim.Adam(restored.parameters()).load_state_dict(ckpt["optimizer_state"]["generator"])


def test_load_rejects_non_standard_checkpoint(tmp_path):
    torch.save({"weights": 1}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="not a standard"):
        load_checkpoint(tmp_path / "x.pt")
