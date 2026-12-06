"""Load checkpoints and bind the normalization statistics they were trained with."""

from pathlib import Path
from typing import Any, Dict

import torch

from src.training.layer_registry import LayerRegistry
from src.training.setup import prepare_tiles_and_splits
from src.training.training_config import ResolvedTrainingPaths, get_normalization_stats

NORMALIZATION_KEY = "normalization_stats"
RECOMPUTE_HINT = "Re-run with --recompute-normalization to rebuild them from the config's train split."


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def bind_checkpoint_normalization(
    config: dict,
    resolved: ResolvedTrainingPaths,
    checkpoint: Dict[str, Any],
    checkpoint_path: Path,
    recompute: bool,
) -> Dict[str, Dict[str, float]]:
    registry = resolved.layer_registry
    if not registry.needs_normalization_stats():
        return {}
    stats = (
        _fit_stats_from_train_split(config, resolved)
        if recompute
        else _stats_from_checkpoint(checkpoint, checkpoint_path)
    )
    _ensure_consistent_stats(registry, stats, checkpoint_path)
    registry.set_normalization_stats(stats)
    return stats


def _stats_from_checkpoint(checkpoint: Dict[str, Any], checkpoint_path: Path) -> Dict[str, Dict[str, float]]:
    if NORMALIZATION_KEY not in checkpoint:
        raise ValueError(
            f"Checkpoint {checkpoint_path} has no {NORMALIZATION_KEY} (saved before they were stored). "
            + RECOMPUTE_HINT
        )
    return checkpoint[NORMALIZATION_KEY]


def _fit_stats_from_train_split(config: dict, resolved: ResolvedTrainingPaths) -> Dict[str, Dict[str, float]]:
    train_tiles, _, _, _ = prepare_tiles_and_splits(config, resolved)
    extended_path = resolved.filtered_tiles_path.parent / "extended_training_tiles.json"
    use_bg_aug = config["data"].get("use_background_and_augmentation", False)
    return get_normalization_stats(train_tiles, resolved.layer_registry, use_bg_aug, extended_path)


def _ensure_consistent_stats(
    registry: LayerRegistry, stats: Dict[str, Dict[str, float]], checkpoint_path: Path,
) -> None:
    if registry.normalization_stats and registry.normalization_stats != stats:
        raise ValueError(
            f"Checkpoint {checkpoint_path} was trained with different normalization stats "
            "than the other checkpoints in this run; evaluate them separately."
        )
