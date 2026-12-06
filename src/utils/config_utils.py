"""
Training config utilities: hyperparameter application from YAML or MLflow run.
"""

import logging
from typing import Any


def get_training_path_key(mode: str, tile_size: int) -> str:
    """Return the paths config key for (mode, tile_size). Synthetic uses synthetic_parenthesis_256 or _512."""
    if mode == "synthetic_parenthesis":
        return f"synthetic_parenthesis_{tile_size}"
    if tile_size == 256:
        return mode
    return f"{mode}_512"


logger = logging.getLogger(__name__)

# Mapping from best_hyperparameters.yaml "hyperparameters" keys to config paths (tuple of keys)
def parse_param_value(s: str) -> Any:
    if s in ("True", "true"):
        return True
    if s in ("False", "false"):
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s
