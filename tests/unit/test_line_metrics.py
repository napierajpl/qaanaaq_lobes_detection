import numpy as np
import pytest

from src.evaluation.line_metrics import (
    LineMatchCounts,
    label_line_mask,
    match_lines,
    prediction_centerline,
)


def _vertical_line(col, shape=(64, 64)):
    mask = np.zeros(shape, dtype=bool)
    mask[8:56, col] = True
    return mask


def test_label_line_mask_is_the_proximity_core():
    proximity = np.zeros((8, 8), dtype=np.float32)
    proximity[3, :] = 20.0
    proximity[4, :] = 19.0
    assert label_line_mask(proximity).sum() == 8


def test_prediction_centerline_thins_a_band_to_one_pixel_width():
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[8:56, 20:30] = 0.9
    line = prediction_centerline(prob, threshold=0.5)
    assert line.sum() <= 48 + 4
    assert line[:, 24:26].any()


def test_prediction_centerline_reaches_the_tile_border():
    prob = np.zeros((128, 128), dtype=np.float32)
    prob[:, 21:60] = 0.9
    line = prediction_centerline(prob, threshold=0.5)
    rows_with_line = np.unique(np.where(line)[0])
    assert len(rows_with_line) >= 124


@pytest.mark.parametrize("offset, tolerance, expected", [
    (3, 2, 0.0),
    (3, 3, 1.0),
    (3, 5, 1.0),
])
def test_match_lines_counts_pixels_within_tolerance(offset, tolerance, expected):
    label = _vertical_line(30)
    pred = _vertical_line(30 + offset)
    counts = match_lines(pred, label, tolerances_px=(tolerance,))
    assert counts.precision(tolerance) == pytest.approx(expected)
    assert counts.recall(tolerance) == pytest.approx(expected)


def test_extra_predicted_segment_lowers_precision_not_recall():
    label = _vertical_line(30)
    pred = _vertical_line(30) | _vertical_line(50)
    counts = match_lines(pred, label, tolerances_px=(2,))
    assert counts.recall(2) == pytest.approx(1.0)
    assert counts.precision(2) == pytest.approx(0.5)
    assert counts.f1(2) == pytest.approx(2 / 3)


def test_counts_add_across_tiles_pixel_weighted():
    a = match_lines(_vertical_line(30), _vertical_line(30), (2,))
    b = match_lines(_vertical_line(50), _vertical_line(30), (2,))
    total = LineMatchCounts.empty((2,))
    total.add(a)
    total.add(b)
    assert total.recall(2) == pytest.approx(0.5)
    assert total.precision(2) == pytest.approx(0.5)


def test_empty_label_and_empty_prediction_give_no_counts():
    counts = match_lines(np.zeros((8, 8), bool), np.zeros((8, 8), bool), (2,))
    assert counts.n_label_px == 0 and counts.n_pred_px == 0
    assert np.isnan(counts.recall(2)) and np.isnan(counts.precision(2))
