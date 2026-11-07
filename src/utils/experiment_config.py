"""Load an experiment YAML merged over configs/training_config.yaml."""

import copy
from pathlib import Path

import yaml

RUN_ONLY_KEYS = ("experiment_name", "mode", "run_intention", "init_weights_from", "resume_from")


def deep_merge(base: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_experiment_config(project_root: Path, experiment_yaml: Path) -> dict:
    with open(project_root / "configs" / "training_config.yaml", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    with open(experiment_yaml, encoding="utf-8") as f:
        overrides = yaml.safe_load(f) or {}
    for key in RUN_ONLY_KEYS:
        overrides.pop(key, None)
    return deep_merge(base, overrides)
