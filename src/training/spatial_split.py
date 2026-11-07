"""Block-wise spatial train/val/test split for overlapping tile grids.

Tiles are grouped into square blocks of the tile grid. Whole blocks go to one
split, so neighbouring (overlapping) tiles never straddle train and hold-out.
Training tiles that still overlap a hold-out tile at a block border are dropped.
Among random block assignments the one closest to the requested split sizes and
to the overall illumination mix is kept.
"""

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

Tile = dict
GridPos = Tuple[int, int]


@dataclass(frozen=True)
class PixelBounds:
    row_start: int
    row_end: int
    col_start: int
    col_end: int


@dataclass(frozen=True)
class SpatialSplitConfig:
    block_tiles: int = 4
    random_seed: int = 42
    n_candidates: int = 500
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    illumination_weight: float = 2.0


def load_pixel_bounds(registry_path: Path) -> Tuple[Dict[str, PixelBounds], int]:
    with open(registry_path, encoding="utf-8") as f:
        registry = json.load(f)
    meta = registry["metadata"]
    stride = int(meta["tile_size"] * (1.0 - meta["overlap"]))
    bounds = {
        tile_id: PixelBounds(**entry["pixel_bounds"])
        for tile_id, entry in registry["tiles"].items()
    }
    return bounds, stride


def grid_position(bounds: PixelBounds, stride: int) -> GridPos:
    return round(bounds.row_start / stride), round(bounds.col_start / stride)


def bounds_overlap(a: PixelBounds, b: PixelBounds) -> bool:
    rows = a.row_start < b.row_end and b.row_start < a.row_end
    cols = a.col_start < b.col_end and b.col_start < a.col_end
    return rows and cols


def illumination_shares(tiles: Sequence[Tile]) -> Dict[str, float]:
    counts = Counter(t["illumination"] for t in tiles)
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def _blocks(tiles: Sequence[Tile], bounds: Dict[str, PixelBounds], stride: int,
            block_tiles: int) -> Dict[GridPos, List[Tile]]:
    blocks: Dict[GridPos, List[Tile]] = {}
    for tile in tiles:
        row, col = grid_position(bounds[tile["tile_id"]], stride)
        blocks.setdefault((row // block_tiles, col // block_tiles), []).append(tile)
    return blocks


def _assign_blocks(order: List[GridPos], blocks: Dict[GridPos, List[Tile]],
                   n_total: int, cfg: SpatialSplitConfig) -> Dict[GridPos, str]:
    targets = {"val": cfg.val_fraction * n_total, "test": cfg.test_fraction * n_total}
    filled = {"val": 0, "test": 0}
    assignment: Dict[GridPos, str] = {}
    for block in order:
        split = next((s for s in ("val", "test") if filled[s] < targets[s]), "train")
        assignment[block] = split
        if split != "train":
            filled[split] += len(blocks[block])
    return assignment


def _gather(assignment: Dict[GridPos, str], blocks: Dict[GridPos, List[Tile]],
            split: str) -> List[Tile]:
    return [t for block, s in assignment.items() if s == split for t in blocks[block]]


def _drop_overlapping(train: List[Tile], holdout: Iterable[Tile],
                      bounds: Dict[str, PixelBounds], stride: int) -> List[Tile]:
    holdout_positions = {grid_position(bounds[t["tile_id"]], stride) for t in holdout}
    kept = []
    for tile in train:
        row, col = grid_position(bounds[tile["tile_id"]], stride)
        neighbours = ((row + dr, col + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1))
        if not any(n in holdout_positions for n in neighbours):
            kept.append(tile)
    return kept


def split_score(parts: Dict[str, List[Tile]], overall: Dict[str, float],
           n_total: int, cfg: SpatialSplitConfig) -> float:
    fractions = {"train": cfg.train_fraction, "val": cfg.val_fraction, "test": cfg.test_fraction}
    size_error = sum(abs(len(parts[s]) / n_total - fractions[s]) for s in fractions)
    illumination_error = 0.0
    for split in ("val", "test"):
        shares = illumination_shares(parts[split])
        illumination_error += sum(abs(shares.get(k, 0.0) - v) for k, v in overall.items())
    return size_error + cfg.illumination_weight * illumination_error


def create_spatial_splits(
    tiles: Sequence[Tile],
    bounds: Dict[str, PixelBounds],
    stride: int,
    config: SpatialSplitConfig,
) -> Tuple[List[Tile], List[Tile], List[Tile], dict]:
    blocks = _blocks(tiles, bounds, stride, config.block_tiles)
    overall = illumination_shares(tiles)
    rng = random.Random(config.random_seed)
    best = None
    for candidate in range(config.n_candidates):
        order = sorted(blocks)
        rng.shuffle(order)
        assignment = _assign_blocks(order, blocks, len(tiles), config)
        parts = {s: _gather(assignment, blocks, s) for s in ("train", "val", "test")}
        parts["train"] = _drop_overlapping(parts["train"], parts["val"] + parts["test"], bounds, stride)
        score = split_score(parts, overall, len(tiles), config)
        if best is None or score < best[0]:
            best = (score, candidate, parts)
    score, candidate, parts = best
    report = _report(parts, tiles, overall, config, candidate, score, len(blocks))
    return parts["train"], parts["val"], parts["test"], report


def _report(parts: Dict[str, List[Tile]], tiles: Sequence[Tile], overall: Dict[str, float],
            cfg: SpatialSplitConfig, candidate: int, score: float, n_blocks: int) -> dict:
    kept = sum(len(p) for p in parts.values())
    return {
        "strategy": "spatial_blocks",
        "block_tiles": cfg.block_tiles,
        "random_seed": cfg.random_seed,
        "n_candidates": cfg.n_candidates,
        "chosen_candidate": candidate,
        "score": round(score, 4),
        "n_blocks": n_blocks,
        "sizes": {s: len(p) for s, p in parts.items()},
        "dropped_train_tiles": len(tiles) - kept,
        "illumination": {
            "all": {k: round(v, 3) for k, v in overall.items()},
            **{s: {k: round(v, 3) for k, v in illumination_shares(p).items()} for s, p in parts.items()},
        },
    }
