#!/usr/bin/env python3
"""Evaluate a binary checkpoint on a split: IoU plus tolerance-based line precision/recall.

Example:
  poetry run python scripts/eval_line_metrics.py \
      --config configs/experiments/ladder_39_rgb_spatial_split.yaml \
      --checkpoint data/models/production/best_model_ladder_39_rgb_spatial_split.pt \
      --split val --thresholds 0.3,0.4,0.5 --tolerances 5,10,15
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List

import torch

from src.evaluation.checkpoint_eval import (
    EvalOptions,
    MeanEnsemble,
    collect_predictions,
    format_group_table,
    restrict_to_tile_ids,
    score_predictions,
)
from src.training.dataloader import TileDataset
from src.training.setup import build_model_and_training_components, prepare_tiles_and_splits
from src.inference.checkpoint_loader import bind_checkpoint_normalization, load_checkpoint
from src.training.training_config import resolve_training_paths, validate_in_channels
from src.utils.experiment_config import load_experiment_config
from src.utils.path_utils import get_project_root, resolve_path

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger(__name__)

SPLIT_INDEX = {"train": (0,), "val": (1,), "test": (2,), "holdout": (1, 2)}


def _parse_list(text: str, cast) -> List:
    return [cast(x) for x in text.split(",") if x.strip()]


def _select_tiles(splits, split: str, tile_ids_file: Path | None) -> List[dict]:
    tiles = [t for index in SPLIT_INDEX[split] for t in splits[index]]
    if tile_ids_file is None:
        return tiles
    tile_ids = set(json.loads(tile_ids_file.read_text(encoding="utf-8")))
    return restrict_to_tile_ids(tiles, tile_ids)


def _load_model(config: dict, state: dict, device: torch.device) -> torch.nn.Module:
    in_channels = validate_in_channels(config)
    components = build_model_and_training_components(config, in_channels, device)
    components.model.load_state_dict(state["model_state_dict"], strict=True)
    return components.model


def _load_models(config: dict, states: List[dict], device: torch.device) -> torch.nn.Module:
    models = [_load_model(config, s, device) for s in states]
    return models[0] if len(models) == 1 else MeanEnsemble(models)


def main() -> None:
    project_root = get_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, nargs="+",
                        help="One checkpoint, or several to average their probabilities")
    parser.add_argument("--split", choices=tuple(SPLIT_INDEX), default="val",
                        help="holdout = val + test together")
    parser.add_argument("--tile-ids", type=Path, default=None,
                        help="JSON list of tile_ids; only tiles of the split in this list are scored")
    parser.add_argument("--mode", default="production", choices=("production", "dev"))
    parser.add_argument("--recompute-normalization", action="store_true",
            help="Rebuild normalization stats from the config train split instead of the checkpoint "
                 "(for checkpoints saved before stats were stored).")
    parser.add_argument("--thresholds", default="0.5", help="Comma list of probability thresholds")
    parser.add_argument("--tolerances", default="5,10,15", help="Comma list of tolerances in pixels")
    parser.add_argument("--px-per-m", type=float, default=5.0,
                        help="Pixels per metre, only for the metre labels in the table (0.2 m/px = 5, 0.4 m/px = 2.5)")
    parser.add_argument("--min-object-px", type=int, default=0)
    parser.add_argument("--min-hole-px", type=int, default=0)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    args = parser.parse_args()

    config = load_experiment_config(project_root, resolve_path(args.config, project_root))
    resolved = resolve_training_paths(config, args.mode, project_root, None)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_paths = [resolve_path(c, project_root) for c in args.checkpoint]
    states = [load_checkpoint(path, device) for path in checkpoint_paths]
    for path, state in zip(checkpoint_paths, states):
        bind_checkpoint_normalization(config, resolved, state, path, args.recompute_normalization)
    model = _load_models(config, states, device)

    splits = prepare_tiles_and_splits(config, resolved)
    tiles = _select_tiles(splits, args.split, args.tile_ids)
    dataset = TileDataset(tiles, resolved.targets_dir, resolved.layer_registry,
                          binary_threshold=resolved.binary_threshold, tile_size=resolved.tile_size)

    predictions = collect_predictions(model, dataset, tiles, device)
    results = {}
    for threshold in _parse_list(args.thresholds, float):
        options = EvalOptions(
            threshold=threshold, binary_threshold=resolved.binary_threshold,
            tolerances_px=tuple(_parse_list(args.tolerances, int)),
            min_object_px=args.min_object_px, min_hole_px=args.min_hole_px,
        )
        groups = score_predictions(predictions, options)
        print(f"\n[{args.split}] threshold={threshold:g} min_object={args.min_object_px} "
              f"min_hole={args.min_hole_px} tiles={len(tiles)}")
        print(format_group_table(groups, px_per_m=args.px_per_m))
        results[str(threshold)] = {
            name: {"n_tiles": g.n_tiles, "iou_tile": g.iou.mean_per_tile(), "iou_pooled": g.iou.pooled(),
                   "lines": g.lines.as_table()}
            for name, g in groups.items()
        }
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
