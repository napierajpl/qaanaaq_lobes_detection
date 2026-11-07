import json

import pytest

from src.training.dataloader import create_data_splits
from src.training.setup import split_tiles


def _write_registry(path, rows, cols, stride=358, size=512):
    tiles = {}
    for r in range(rows):
        for c in range(cols):
            tile_id = f"tile_{r:02d}_{c:02d}"
            tiles[tile_id] = {"pixel_bounds": {
                "row_start": r * stride, "row_end": r * stride + size,
                "col_start": c * stride, "col_end": c * stride + size,
            }}
    registry = {"metadata": {"tile_size": size, "overlap": 0.3}, "tiles": tiles}
    path.write_text(json.dumps(registry), encoding="utf-8")
    return [{"tile_id": k, "illumination": "sun"} for k in tiles]


def test_random_strategy_matches_the_legacy_shuffle(tmp_path):
    tiles = _write_registry(tmp_path / "tile_registry.json", 6, 6)
    data_config = {"train_split": 0.7, "val_split": 0.15, "test_split": 0.15}
    train, val, test, report = split_tiles(tiles, data_config, tmp_path / "tile_registry.json")
    legacy = create_data_splits(tiles, 0.7, 0.15, 0.15)
    assert [t["tile_id"] for t in val] == [t["tile_id"] for t in legacy[1]]
    assert report["strategy"] == "random"


def test_spatial_strategy_reads_the_registry_next_to_filtered_tiles(tmp_path):
    tiles = _write_registry(tmp_path / "tile_registry.json", 12, 12)
    data_config = {
        "train_split": 0.7, "val_split": 0.15, "test_split": 0.15,
        "split_strategy": "spatial_blocks",
        "spatial_split": {"block_tiles": 3, "random_seed": 5, "n_candidates": 30},
    }
    train, val, test, report = split_tiles(tiles, data_config, tmp_path / "tile_registry.json")
    assert report["strategy"] == "spatial_blocks"
    assert report["block_tiles"] == 3
    assert len(train) + len(val) + len(test) + report["dropped_train_tiles"] == len(tiles)


def test_unknown_strategy_fails_fast(tmp_path):
    tiles = _write_registry(tmp_path / "tile_registry.json", 4, 4)
    with pytest.raises(ValueError, match="split_strategy"):
        split_tiles(tiles, {"train_split": 0.7, "val_split": 0.15, "test_split": 0.15,
                            "split_strategy": "blocks"}, tmp_path / "tile_registry.json")
