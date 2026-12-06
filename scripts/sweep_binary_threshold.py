#!/usr/bin/env python3
"""Sweep prediction threshold on validation set for binary models; print best val IoU."""

import argparse
import copy
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from src.training.setup import (
    build_model_and_training_components,
    create_training_dataloaders,
    prepare_tiles_and_splits,
)
from src.inference.checkpoint_loader import bind_checkpoint_normalization, load_checkpoint
from src.training.training_config import resolve_training_paths, validate_in_channels
from src.utils.path_utils import get_project_root, resolve_path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _deep_merge(base: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_merged_config(project_root: Path, experiment_yaml: Path) -> dict:
    base_path = project_root / "configs" / "training_config.yaml"
    with open(base_path, encoding="utf-8") as f:
        base = yaml.safe_load(f)
    with open(experiment_yaml, encoding="utf-8") as f:
        overrides = yaml.safe_load(f) or {}
    for key in ("experiment_name", "mode", "run_intention", "init_weights_from", "resume_from"):
        overrides.pop(key, None)
    return _deep_merge(base, overrides)


def _iou_binary(pred: np.ndarray, target: np.ndarray, pred_threshold: float) -> float:
    pb = (pred >= pred_threshold).astype(np.float64)
    tb = (target >= 0.5).astype(np.float64)
    inter = (pb * tb).sum()
    union = pb.sum() + tb.sum() - inter
    if union <= 0:
        return 1.0 if inter <= 0 else 0.0
    return float(inter / union)


def main() -> None:
    project_root = get_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Sweep binary pred threshold on val set")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Experiment YAML (merged with configs/training_config.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Model checkpoint (.pt)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="production",
        choices=("production", "dev"),
    )
    parser.add_argument("--n-steps", type=int, default=41, help="Thresholds from lo to hi (inclusive)")
    parser.add_argument("--lo", type=float, default=0.1, help="Min pred threshold")
    parser.add_argument("--hi", type=float, default=0.9, help="Max pred threshold")
    parser.add_argument("--recompute-normalization", action="store_true",
        help="Rebuild normalization stats from the config train split instead of the checkpoint "
             "(for checkpoints saved before stats were stored).")
    args = parser.parse_args()

    exp_path = resolve_path(args.config, project_root)
    ckpt_path = resolve_path(args.checkpoint, project_root)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    config = _load_merged_config(project_root, exp_path)
    resolved = resolve_training_paths(config, args.mode, project_root, None)
    in_channels = validate_in_channels(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(ckpt_path, device)
    bind_checkpoint_normalization(config, resolved, ckpt, ckpt_path, args.recompute_normalization)

    _, val_tiles, _, _ = prepare_tiles_and_splits(config, resolved, max_tiles=None)
    config["data"] = dict(config.get("data", {}))
    config["data"]["augmentation"] = False
    # Non-empty train set required for create_dataloaders; only val_loader is used below.
    _, val_loader = create_training_dataloaders(val_tiles, val_tiles, resolved, config)
    components = build_model_and_training_components(
        config, in_channels, device,
    )
    model = components.model
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    all_pred: list[np.ndarray] = []
    all_tgt: list[np.ndarray] = []
    with torch.no_grad():
        for features, targets in val_loader:
            features = features.to(device)
            out = model(features).cpu().numpy()
            all_pred.append(out.reshape(-1))
            all_tgt.append(targets.numpy().reshape(-1))

    pred = np.concatenate(all_pred)
    tgt = np.concatenate(all_tgt)
    thresholds = np.linspace(args.lo, args.hi, args.n_steps)
    best_t, best_iou = 0.5, -1.0
    for t in thresholds:
        iou = _iou_binary(pred, tgt, float(t))
        if iou > best_iou:
            best_iou = iou
            best_t = float(t)

    print(f"val tiles: {len(val_tiles)}  pred range [{pred.min():.4f}, {pred.max():.4f}]")
    print(f"best pred_threshold={best_t:.4f}  mean IoU={best_iou:.4f} (binary mask vs target>=0.5)")


if __name__ == "__main__":
    main()
