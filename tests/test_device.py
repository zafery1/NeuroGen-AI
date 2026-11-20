import pytest
import torch

from neurogen.common import device as device_mod
from neurogen.common.device import get_device


def _fake(monkeypatch, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(device_mod, "_mps_available", lambda: mps)


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_priority(monkeypatch, cuda, mps, expected):
    _fake(monkeypatch, cuda, mps)
    assert get_device("auto").type == expected


def test_explicit_cpu_even_when_gpu_available(monkeypatch):
    _fake(monkeypatch, True, True)
    assert get_device("cpu").type == "cpu"


def test_explicit_mps_skips_cuda(monkeypatch):
    _fake(monkeypatch, True, True)
    assert get_device("mps").type == "mps"


@pytest.mark.parametrize("pref", ["cuda", "mps"])
def test_unavailable_request_falls_back_to_cpu(monkeypatch, caplog, pref):
    _fake(monkeypatch, False, False)
    assert get_device(pref).type == "cpu"
    assert "falling back to CPU" in caplog.text


def test_invalid_preference():
    with pytest.raises(ValueError):
        get_device("tpu")


def test_real_device_is_usable():
    dev = get_device("auto")
    assert torch.ones(2, device=dev).sum().item() == 2
