#!/usr/bin/env python3
"""Run model predictions on all boundary tiles and stitch into a single GeoTIFF."""

import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import torch
import yaml

from src.inference.mosaic_predictor import MosaicPredictor
from src.training.dataloader import load_filtered_tiles, create_data_splits
from src.training.setup import build_model_and_training_components
from src.training.training_config import resolve_training_paths, validate_in_channels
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


def _load_boundary_tiles(registry_path: Path) -> list[dict]:
    with open(registry_path, encoding="utf-8") as f:
        registry = json.load(f)
    tiles = registry["tiles"]
    boundary = [
        entry for entry in tiles.values()
        if entry.get("inside_boundary")
        and not entry.get("filtering", {}).get("is_white", True)
    ]
    boundary.sort(key=lambda e: e["tile_idx"])
    return boundary


def _apply_normalization_stats(resolved, config: dict) -> None:
    needs_stats = any(
        l.spec.normalization == "standardize"
        for l in resolved.layer_registry.enabled_layers
    )
    if not needs_stats:
        return
    logger.info("Computing normalization stats from training tiles...")
    all_tiles = load_filtered_tiles(resolved.filtered_tiles_path)
    train_tiles, _, _ = create_data_splits(
        all_tiles,
        train_split=config["data"]["train_split"],
        val_split=config["data"]["val_split"],
        test_split=config["data"]["test_split"],
    )
    tile_ids = [t.get("tile_id", "") for t in train_tiles if t.get("tile_id")]
    stats = resolved.layer_registry.compute_normalization_stats(tile_ids)
    for name, s in stats.items():
        logger.info("  %s: mean=%.4f, std=%.4f", name, s["mean"], s["std"])


def _find_source_raster(project_root: Path) -> Path:
    pipeline_cfg_path = project_root / "configs" / "data_pipeline_paths.yaml"
    with open(pipeline_cfg_path, encoding="utf-8") as f:
        pipeline_cfg = yaml.safe_load(f)
    rgb_rel = pipeline_cfg["raw"]["rgb"]
    return resolve_path(Path(rgb_rel), project_root)


def main() -> None:
    project_root = get_project_root(Path(__file__))

    parser = argparse.ArgumentParser(
        description="Predict all boundary tiles and merge into a single GeoTIFF"
    )
    parser.add_argument(
        "--config", type=Path,
        default="configs/experiments/exp_17_slope_geometry_full.yaml",
        help="Experiment YAML (merged with configs/training_config.yaml)",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default="data/models/production/best_model_exp17.pt",
        help="Model checkpoint (.pt)",
    )
    parser.add_argument(
        "--output", type=Path,
        default="data/predictions/boundary_mosaic_exp17.tif",
        help="Output GeoTIFF path",
    )
    parser.add_argument("--mode", type=str, default="production")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force device (cpu or cuda). Default: auto-detect.",
    )
    parser.add_argument(
        "--max-tiles", type=int, default=None,
        help="Limit number of tiles (for quick testing)",
    )
    args = parser.parse_args()

    exp_path = resolve_path(args.config, project_root)
    ckpt_path = resolve_path(args.checkpoint, project_root)
    output_path = resolve_path(args.output, project_root)

    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    config = _load_merged_config(project_root, exp_path)

    resolved = resolve_training_paths(config, args.mode, project_root, None)
    in_channels = validate_in_channels(config)
    target_mode = (config.get("target_mode") or "proximity").lower()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    config.setdefault("model", {}).setdefault("encoder", {})["pretrained"] = False
    components = build_model_and_training_components(config, in_channels, target_mode, device)
    model = components.model

    logger.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    logger.info("Model loaded (epoch %s)", ckpt.get("epoch", "?"))

    _apply_normalization_stats(resolved, config)

    registry_path = resolved.filtered_tiles_path.parent / "tile_registry.json"
    if not registry_path.exists():
        logger.error("Tile registry not found: %s", registry_path)
        sys.exit(1)

    boundary_tiles = _load_boundary_tiles(registry_path)
    logger.info("Boundary tiles (non-white): %d", len(boundary_tiles))

    if args.max_tiles is not None:
        boundary_tiles = boundary_tiles[: args.max_tiles]
        logger.info("Limited to %d tiles (--max-tiles)", len(boundary_tiles))

    source_raster = _find_source_raster(project_root)
    if not source_raster.exists():
        logger.error("Source raster not found: %s", source_raster)
        sys.exit(1)
    logger.info("Source raster: %s", source_raster)

    tile_size = config["data"].get("tile_size", 512)
    predictor = MosaicPredictor(model, resolved.layer_registry, tile_size, device)
    predictor.predict_boundary_mosaic(
        boundary_tiles, source_raster, output_path, batch_size=args.batch_size,
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
