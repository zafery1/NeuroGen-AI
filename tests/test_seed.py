import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from neurogen.common.seed import make_generator, seed_worker, set_seed


def _draw() -> tuple:
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_same_seed_same_numbers():
    set_seed(123)
    a = _draw()
    set_seed(123)
    assert _draw() == a


def test_different_seed_different_numbers():
    set_seed(1)
    a = _draw()
    set_seed(2)
    assert _draw() != a


def test_deterministic_mode_toggles():
    set_seed(0, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    set_seed(0, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()


def test_dataloader_shuffle_reproducible():
    ds = TensorDataset(torch.arange(50))

    def order(seed: int) -> list[int]:
        loader = DataLoader(ds, batch_size=10, shuffle=True, generator=make_generator(seed), worker_init_fn=seed_worker)
        return torch.cat([b[0] for b in loader]).tolist()

    assert order(7) == order(7)
    assert order(7) != order(8)


def test_seed_worker_runs():
    torch.manual_seed(5)
    seed_worker(0)  # must not raise outside a worker process
