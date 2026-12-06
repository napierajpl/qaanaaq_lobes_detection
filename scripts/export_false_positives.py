#!/usr/bin/env python3
"""Export high-confidence predicted components with no labelled line nearby, for QGIS review.

Each row is one connected predicted component (probability >= threshold) whose nearest
labelled line is farther than ``--min-distance-px``. The ``review`` column is empty for
the reviewer to fill with lobe / not_lobe / unsure. Components that overlap an already
exported one (tiles overlap by 30%) are skipped.

Example:
  poetry run python scripts/export_false_positives.py \
      --config configs/experiments/ladder_39_rgb_spatial_split.yaml \
      --checkpoint data/models/production/best_model_ladder_39_rgb_spatial_split.pt \
      --split val test --top-n 60 --out personal/qgis/fp_review_ladder39.gpkg
"""

import argparse
import logging
from pathlib import Path
from typing import List

import geopandas as gpd
import rasterio
import torch

from src.evaluation.checkpoint_eval import predict_tiles
from src.evaluation.false_positive_components import component_polygons, find_unlabelled_components
from src.training.dataloader import TileDataset
from src.training.setup import build_model_and_training_components, prepare_tiles_and_splits
from src.inference.checkpoint_loader import bind_checkpoint_normalization, load_checkpoint
from src.training.training_config import resolve_training_paths, validate_in_channels
from src.utils.experiment_config import load_experiment_config
from src.utils.path_utils import get_project_root, resolve_path

logging.basicConfig(level=logging.WARNING, format="%(message)s")

SPLIT_INDEX = {"train": 0, "val": 1, "test": 2}


def _target_georef(targets_dir: Path, tile: dict):
    path = targets_dir / tile["targets_path"].replace("\\", "/")
    with rasterio.open(path) as src:
        return src.transform, src.crs


def _is_duplicate(polygon, kept: List, min_overlap: float = 0.5) -> bool:
    for other in kept:
        if polygon.intersects(other) and polygon.intersection(other).area >= min_overlap * polygon.area:
            return True
    return False


def main() -> None:
    project_root = get_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", nargs="+", choices=tuple(SPLIT_INDEX), default=["val", "test"])
    parser.add_argument("--mode", default="production", choices=("production", "dev"))
    parser.add_argument("--recompute-normalization", action="store_true",
            help="Rebuild normalization stats from the config train split instead of the checkpoint "
                 "(for checkpoints saved before stats were stored).")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-distance-px", type=float, default=25, help="25 px = 5 m at 0.2 m/px")
    parser.add_argument("--min-area-px", type=int, default=400, help="400 px = 16 m²")
    parser.add_argument("--top-n", type=int, default=60)
    parser.add_argument("--out", type=Path, required=True, help=".gpkg or .shp")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = load_experiment_config(project_root, resolve_path(args.config, project_root))
    resolved = resolve_training_paths(config, args.mode, project_root, None)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    components = build_model_and_training_components(config, validate_in_channels(config), "binary", device)
    state = load_checkpoint(resolve_path(args.checkpoint, project_root), device)
    bind_checkpoint_normalization(config, resolved, state, args.checkpoint, args.recompute_normalization)
    components.model.load_state_dict(state["model_state_dict"], strict=True)

    splits = prepare_tiles_and_splits(config, resolved)
    tiles = [t for name in args.split for t in splits[SPLIT_INDEX[name]]]
    dataset = TileDataset(tiles, resolved.targets_dir, resolved.layer_registry,
                          binary_threshold=resolved.binary_threshold, tile_size=resolved.tile_size)

    rows, crs = [], None
    for index, prob, proximity in predict_tiles(components.model, dataset, device):
        tile = tiles[index]
        found = find_unlabelled_components(prob, proximity, args.threshold, args.min_distance_px, args.min_area_px)
        if not found:
            continue
        transform, crs = _target_georef(resolved.targets_dir, tile)
        for comp, polygon in zip(found, component_polygons(found, transform)):
            rows.append({
                "tile_id": tile["tile_id"], "illumination": tile.get("illumination"),
                "area_m2": round(comp.area_px * abs(transform.a * transform.e), 1),
                "mean_prob": round(comp.mean_prob, 3), "max_prob": round(comp.max_prob, 3),
                "dist_m": round(comp.min_distance_px * abs(transform.a), 1) if comp.min_distance_px != float("inf") else None,
                "score": round(comp.area_px * comp.mean_prob, 1), "review": "", "geometry": polygon,
            })

    rows.sort(key=lambda r: r["score"], reverse=True)
    kept, kept_geoms = [], []
    for row in rows:
        if _is_duplicate(row["geometry"], kept_geoms):
            continue
        kept.append(row)
        kept_geoms.append(row["geometry"])
        if len(kept) >= args.top_n:
            break

    gdf = gpd.GeoDataFrame(kept, geometry="geometry", crs=crs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    driver = "GPKG" if args.out.suffix.lower() == ".gpkg" else "ESRI Shapefile"
    gdf.to_file(args.out, driver=driver)
    print(f"candidates {len(rows)}, exported {len(kept)} to {args.out}")


if __name__ == "__main__":
    main()
