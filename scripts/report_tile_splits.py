#!/usr/bin/env python3
"""Report the train/val/test split an experiment config produces and check for tile overlap.

Writes the tile-id assignment and the split report to
``<tiles dir>/splits/<strategy>.json`` so the split can be inspected or reused.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from src.training.dataloader import load_filtered_tiles
from src.training.setup import split_tiles
from src.training.spatial_split import PixelBounds, bounds_overlap, load_pixel_bounds
from src.training.training_config import resolve_training_paths
from src.utils.experiment_config import load_experiment_config
from src.utils.path_utils import get_project_root, resolve_path

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def holdout_overlap(train: List[dict], holdout: List[dict], bounds: Dict[str, PixelBounds]) -> dict:
    train_bounds = [bounds[t["tile_id"]] for t in train]
    overlapping = sum(
        any(bounds_overlap(bounds[h["tile_id"]], tb) for tb in train_bounds) for h in holdout
    )
    return {"holdout_tiles": len(holdout), "overlapping_a_train_tile": overlapping}


def split_file_name(report: dict, split_name: Optional[str]) -> str:
    if split_name:
        return f"{split_name}.json"
    if report["strategy"] == "random":
        return "random.json"
    return f"spatial_blocks_b{report['block_tiles']}_s{report['random_seed']}.json"


def main() -> None:
    project_root = get_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML")
    parser.add_argument("--mode", default="production", choices=("production", "dev"))
    parser.add_argument("--filtered-tiles", type=Path, default=None,
                        help="Tile list JSON overriding the one from the config paths")
    parser.add_argument("--split-name", default=None,
                        help="Output file stem under <tiles dir>/splits (default: from strategy settings)")
    args = parser.parse_args()

    config = load_experiment_config(project_root, resolve_path(args.config, project_root))
    resolved = resolve_training_paths(config, args.mode, project_root, args.filtered_tiles)
    tiles_dir = resolved.filtered_tiles_path.parent
    registry_path = tiles_dir / "tile_registry.json"

    all_tiles = load_filtered_tiles(resolved.filtered_tiles_path)
    train, val, test, report = split_tiles(all_tiles, config["data"], registry_path)
    bounds, _ = load_pixel_bounds(registry_path)
    report["overlap_check"] = {
        "val": holdout_overlap(train, val, bounds),
        "test": holdout_overlap(train, test, bounds),
    }
    logger.info(json.dumps(report, indent=2))

    out_dir = tiles_dir / "splits"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / split_file_name(report, args.split_name)
    payload = {
        "report": report,
        "tile_ids": {
            "train": [t["tile_id"] for t in train],
            "val": [t["tile_id"] for t in val],
            "test": [t["tile_id"] for t in test],
        },
    }
    out_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
