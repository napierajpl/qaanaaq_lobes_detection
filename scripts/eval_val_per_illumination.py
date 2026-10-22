#!/usr/bin/env python3
"""Run validation on a checkpoint and report IoU split by illumination tag.

Loads the validation set the same way training does (for the given experiment
config), runs validate() once, and prints per-illumination IoU alongside the
combined metric.
"""

import argparse
import copy
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Tuple, List

import torch
import yaml

from src.training.loss_factory import create_criterion
from src.training.setup import (
    build_model_and_training_components,
    create_training_dataloaders,
    prepare_tiles_and_splits,
)
from src.training.trainer import validate
from src.training.training_config import (
    resolve_training_paths,
    validate_in_channels,
    get_normalization_stats,
)
from src.utils.path_utils import get_project_root, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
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


def _illumination_breakdown(val_tiles: List[dict]) -> Counter:
    return Counter(str(t.get("illumination") or "unknown") for t in val_tiles)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default="configs/experiments/exp_21_sun_shadow_no_flag.yaml",
        help="Experiment YAML (merged with configs/training_config.yaml)",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default="data/models/production/best_model_exp21_e7.pt",
        help="Checkpoint (.pt) to evaluate",
    )
    parser.add_argument("--mode", type=str, default="production")
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force device (cpu or cuda). Default: auto-detect.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override val batch size (default: from config).",
    )
    return parser.parse_args()


def _build_model(config: dict, in_channels: int, target_mode: str, device: torch.device):
    config.setdefault("model", {}).setdefault("encoder", {})["pretrained"] = False
    return build_model_and_training_components(config, in_channels, target_mode, device)


def _build_val_loader(config: dict, args: argparse.Namespace, project_root: Path) -> Tuple[List[dict], torch.utils.data.DataLoader, dict]:
    resolved = resolve_training_paths(config, args.mode, project_root, None)
    train_tiles, val_tiles, _, _ = prepare_tiles_and_splits(config, resolved)
    extended_path = resolved.filtered_tiles_path.parent / "extended_training_tiles.json"
    use_bg_aug = config["data"].get("use_background_and_augmentation", False)
    get_normalization_stats(
        train_tiles, resolved.layer_registry, use_bg_aug, extended_path,
    )
    if args.batch_size is not None:
        config["training"]["batch_size"] = int(args.batch_size)
    _, val_loader = create_training_dataloaders(train_tiles, val_tiles, resolved, config)
    return val_tiles, val_loader, {"resolved": resolved, "train_tiles": train_tiles}


def main() -> None:
    project_root = get_project_root(Path(__file__))
    args = _parse_args()

    exp_path = resolve_path(args.config, project_root)
    ckpt_path = resolve_path(args.checkpoint, project_root)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    config = _load_merged_config(project_root, exp_path)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    logger.info("Config: %s", exp_path)
    logger.info("Checkpoint: %s", ckpt_path)

    in_channels = validate_in_channels(config)
    target_mode = (config.get("target_mode") or "proximity").lower()

    val_tiles, val_loader, _ctx = _build_val_loader(config, args, project_root)
    breakdown = _illumination_breakdown(val_tiles)
    logger.info("Val tile illumination breakdown: %s", dict(breakdown))

    components = _build_model(config, in_channels, target_mode, device)
    model = components.model
    criterion = create_criterion(config["training"], target_mode=target_mode)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    logger.info("Loaded epoch=%s metrics_at_save=%s",
                ckpt.get("epoch", "?"),
                {k: ckpt["metrics"][k] for k in ("val_loss", "val_iou", "val_mae")
                 if k in ckpt.get("metrics", {})})

    iou_threshold = (
        0.5 if target_mode == "binary"
        else float(config["training"].get("iou_threshold", 5.0))
    )

    result = validate(
        model, val_loader, criterion, device, epoch=int(ckpt.get("epoch", 0)),
        iou_threshold=iou_threshold,
        val_tile_list=val_tiles,
        return_best_tile=False,
        return_batch_losses=False,
    )

    print("\n=== Validation summary ===")
    for k in (
        "val_loss", "val_mae", "val_rmse", "val_iou",
        "val_iou_sun", "val_iou_shadow", "val_iou_mixed", "val_iou_ambiguous",
        "val_iou_unknown",
    ):
        if k in result.metrics:
            count_key = k.replace("val_iou_", "val_count_") if k.startswith("val_iou_") and k != "val_iou" else None
            count = int(result.metrics.get(count_key, 0)) if count_key and count_key in result.metrics else None
            if count is None:
                print(f"  {k:<22} = {result.metrics[k]:.4f}")
            else:
                print(f"  {k:<22} = {result.metrics[k]:.4f}  (n={count})")
    print("=" * 30)


if __name__ == "__main__":
    main()
