import pytest

from src.training.spatial_split import (
    PixelBounds,
    SpatialSplitConfig,
    bounds_overlap,
    create_spatial_splits,
    grid_position,
    illumination_shares,
)


def _grid_tiles(rows, cols, stride=358, size=512, illumination=None):
    tiles, bounds = [], {}
    for r in range(rows):
        for c in range(cols):
            tile_id = f"tile_{r:02d}_{c:02d}"
            tiles.append({
                "tile_id": tile_id,
                "illumination": illumination(r, c) if illumination else "sun",
            })
            bounds[tile_id] = PixelBounds(r * stride, r * stride + size, c * stride, c * stride + size)
    return tiles, bounds


def test_grid_position_rounds_the_adjusted_boundary_tile():
    assert grid_position(PixelBounds(716, 1228, 0, 512), stride=358) == (2, 0)
    assert grid_position(PixelBounds(35988, 36500, 29640, 30152), stride=358) == (101, 83)


@pytest.mark.parametrize("a, b, expected", [
    (PixelBounds(0, 512, 0, 512), PixelBounds(358, 870, 0, 512), True),
    (PixelBounds(0, 512, 0, 512), PixelBounds(716, 1228, 0, 512), False),
    (PixelBounds(0, 512, 0, 512), PixelBounds(358, 870, 358, 870), True),
    (PixelBounds(0, 512, 0, 512), PixelBounds(0, 512, 512, 1024), False),
])
def test_bounds_overlap_requires_shared_pixels(a, b, expected):
    assert bounds_overlap(a, b) is expected


def test_illumination_shares_sum_to_one():
    tiles = [{"illumination": "sun"}] * 3 + [{"illumination": "shadow"}]
    shares = illumination_shares(tiles)
    assert shares == {"sun": 0.75, "shadow": 0.25}


def test_spatial_splits_leave_no_holdout_tile_overlapping_a_training_tile():
    tiles, bounds = _grid_tiles(12, 12)
    cfg = SpatialSplitConfig(block_tiles=3, random_seed=1, n_candidates=50)
    train, val, test, _ = create_spatial_splits(tiles, bounds, stride=358, config=cfg)
    holdout = val + test
    for t in train:
        for h in holdout:
            assert not bounds_overlap(bounds[t["tile_id"]], bounds[h["tile_id"]])
    assert len(train) + len(val) + len(test) < len(tiles)
    ids = [t["tile_id"] for t in train + val + test]
    assert len(ids) == len(set(ids))


def test_spatial_splits_keep_illumination_shares_close_to_the_whole_set():
    def illumination(r, c):
        return "shadow" if (r + c) % 3 == 0 else "sun"

    tiles, bounds = _grid_tiles(15, 15, illumination=illumination)
    cfg = SpatialSplitConfig(block_tiles=3, random_seed=3, n_candidates=200)
    train, val, test, report = create_spatial_splits(tiles, bounds, stride=358, config=cfg)
    overall = illumination_shares(tiles)
    for part in (val, test):
        shares = illumination_shares(part)
        assert abs(shares["shadow"] - overall["shadow"]) < 0.08
    assert 0.10 <= len(val) / len(tiles) <= 0.22
    assert 0.10 <= len(test) / len(tiles) <= 0.22
    assert report["dropped_train_tiles"] == len(tiles) - len(train) - len(val) - len(test)


def test_spatial_splits_are_deterministic_for_a_seed():
    tiles, bounds = _grid_tiles(10, 10)
    cfg = SpatialSplitConfig(block_tiles=2, random_seed=7, n_candidates=20)
    first = create_spatial_splits(tiles, bounds, stride=358, config=cfg)
    second = create_spatial_splits(tiles, bounds, stride=358, config=cfg)
    assert [t["tile_id"] for t in first[1]] == [t["tile_id"] for t in second[1]]


def test_score_prefers_assignments_that_drop_fewer_training_tiles():
    from src.training.spatial_split import split_score

    sun = {"illumination": "sun"}
    overall = {"sun": 1.0}
    cfg = SpatialSplitConfig()
    few_dropped = {"train": [sun] * 70, "val": [sun] * 15, "test": [sun] * 15}
    many_dropped = {"train": [sun] * 50, "val": [sun] * 15, "test": [sun] * 15}
    assert split_score(few_dropped, overall, 100, cfg) < split_score(many_dropped, overall, 100, cfg)


def test_missing_bounds_fail_fast():
    tiles, bounds = _grid_tiles(4, 4)
    del bounds["tile_00_00"]
    with pytest.raises(KeyError):
        create_spatial_splits(tiles, bounds, stride=358, config=SpatialSplitConfig())
