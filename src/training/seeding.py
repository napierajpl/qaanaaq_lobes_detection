import random

import numpy as np
import torch

DEFAULT_SEED = 42


def seed_from_config(config: dict) -> int:
    return int(config.get("training", {}).get("seed", DEFAULT_SEED))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
