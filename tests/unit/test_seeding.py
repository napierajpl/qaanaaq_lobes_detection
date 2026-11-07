import random

import numpy as np
import torch

from src.training.seeding import seed_everything


def _draw():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_same_seed_gives_same_draws_from_all_three_generators():
    seed_everything(7)
    first = _draw()
    seed_everything(7)
    second = _draw()
    assert first == second


def test_different_seed_gives_different_torch_draw():
    seed_everything(7)
    a = float(torch.rand(1))
    seed_everything(8)
    b = float(torch.rand(1))
    assert a != b


def test_seed_from_config_defaults_to_42():
    from src.training.seeding import seed_from_config

    assert seed_from_config({"training": {}}) == 42
    assert seed_from_config({"training": {"seed": 3}}) == 3
