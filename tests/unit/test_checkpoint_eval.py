import numpy as np
import pytest
import torch

from src.evaluation.checkpoint_eval import (
    EvalOptions,
    IoUCounts,
    clean_mask,
    evaluate_tiles,
    format_group_table,
)


def test_mean_ensemble_averages_member_probabilities():
    from src.evaluation.checkpoint_eval import MeanEnsemble

    class Constant(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def forward(self, x):
            return torch.full_like(x, self.value)

    ensemble = MeanEnsemble([Constant(0.2), Constant(0.6)])
    out = ensemble(torch.zeros(1, 1, 2, 2))
    assert torch.allclose(out, torch.full((1, 1, 2, 2), 0.4))
    with pytest.raises(ValueError):
        MeanEnsemble([])


def test_restrict_to_tile_ids_keeps_order_and_only_listed_tiles():
    from src.evaluation.checkpoint_eval import restrict_to_tile_ids

    tiles = [{"tile_id": "tile_0001"}, {"tile_id": "tile_0002"}, {"tile_id": "tile_0003"}]
    kept = restrict_to_tile_ids(tiles, {"tile_0003", "tile_0001", "tile_9999"})
    assert [t["tile_id"] for t in kept] == ["tile_0001", "tile_0003"]


def test_restrict_to_tile_ids_fails_when_nothing_matches():
    from src.evaluation.checkpoint_eval import restrict_to_tile_ids

    with pytest.raises(ValueError, match="None of the"):
        restrict_to_tile_ids([{"tile_id": "tile_0001"}], {"tile_0002"})


def test_iou_counts_pool_and_average_differently():
    counts = IoUCounts()
    counts.add(np.array([[1, 1, 0, 0]], bool), np.array([[1, 0, 0, 0]], bool))
    counts.add(np.array([[0, 0, 0, 0]], bool), np.array([[0, 0, 0, 0]], bool))
    assert counts.pooled() == pytest.approx(0.5)
    assert counts.mean_per_tile() == pytest.approx(0.75)


def test_clean_mask_removes_small_objects_and_fills_small_holes():
    mask = np.zeros((20, 20), bool)
    mask[2:12, 2:12] = True
    mask[6, 6] = False
    mask[16, 16] = True
    cleaned = clean_mask(mask, min_object_px=4, min_hole_px=4)
    assert cleaned[6, 6] and not cleaned[16, 16]


class _ProximityDataset(torch.utils.data.Dataset):
    def __init__(self, proximities):
        self.proximities = proximities

    def __len__(self):
        return len(self.proximities)

    def __getitem__(self, idx):
        prox = torch.from_numpy(self.proximities[idx]).float().unsqueeze(0)
        return prox / 20.0, prox


class _Identity(torch.nn.Module):
    def forward(self, x):
        return x


def _proximity_line(col):
    prox = np.zeros((128, 128), np.float32)
    for d in range(0, 20):
        for c in (col - d, col + d):
            if 0 <= c < 128:
                prox[:, c] = np.maximum(prox[:, c], 20 - d)
    return prox


def test_evaluate_tiles_groups_by_illumination_and_matches_perfect_predictions():
    tiles = [{"tile_id": "a", "illumination": "sun"}, {"tile_id": "b", "illumination": "shadow"}]
    dataset = _ProximityDataset([_proximity_line(40), _proximity_line(80)])
    sink = {}
    groups = evaluate_tiles(
        _Identity(), dataset, tiles, torch.device("cpu"),
        EvalOptions(threshold=0.05, tolerances_px=(2,)), probability_sink=sink,
    )
    assert set(groups) == {"all", "sun", "shadow"}
    assert groups["all"].n_tiles == 2 and groups["sun"].n_tiles == 1
    assert groups["all"].iou.pooled() == pytest.approx(1.0)
    assert groups["all"].lines.recall(2) == pytest.approx(1.0)
    assert set(sink) == {"a", "b"}
    table = format_group_table(groups)
    assert "P@0.4m" in table and "shadow" in table


def test_format_group_table_labels_tolerances_in_metres_for_the_given_pixel_size():
    tiles = [{"tile_id": "a", "illumination": "sun"}]
    dataset = _ProximityDataset([_proximity_line(40)])
    groups = evaluate_tiles(
        _Identity(), dataset, tiles, torch.device("cpu"),
        EvalOptions(threshold=0.05, tolerances_px=(3, 5, 8)),
    )
    table = format_group_table(groups, px_per_m=2.5)
    assert "P@1.2m" in table and "R@2m" in table and "F1@3.2m" in table
