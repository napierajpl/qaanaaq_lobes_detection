import numpy as np
import pytest
from affine import Affine

from src.evaluation.false_positive_components import (
    FalsePositiveComponent,
    component_polygons,
    find_unlabelled_components,
)


def _proximity_with_line(col, shape=(64, 64)):
    prox = np.zeros(shape, np.float32)
    prox[:, col] = 20.0
    return prox


def test_components_far_from_the_label_line_are_returned_with_scores():
    prob = np.zeros((64, 64), np.float32)
    prob[10:20, 5:15] = 0.9        # far from the line at col 50
    prob[30:34, 48:52] = 0.7       # touches the line
    components = find_unlabelled_components(
        prob, _proximity_with_line(50), threshold=0.5, min_distance_px=10, min_area_px=4,
    )
    assert len(components) == 1
    comp = components[0]
    assert comp.area_px == 100
    assert comp.mean_prob == pytest.approx(0.9)
    assert comp.min_distance_px > 10


def test_small_components_are_ignored():
    prob = np.zeros((64, 64), np.float32)
    prob[10:12, 5:6] = 0.9
    assert find_unlabelled_components(prob, _proximity_with_line(50), 0.5, 10, min_area_px=4) == []


def test_tile_without_label_keeps_all_components():
    prob = np.zeros((64, 64), np.float32)
    prob[10:20, 5:15] = 0.9
    components = find_unlabelled_components(prob, np.zeros((64, 64), np.float32), 0.5, 10, 4)
    assert len(components) == 1 and np.isinf(components[0].min_distance_px)


def test_component_polygons_are_georeferenced_with_the_tile_transform():
    prob = np.zeros((64, 64), np.float32)
    prob[10:20, 5:15] = 0.9
    components = find_unlabelled_components(prob, np.zeros((64, 64), np.float32), 0.5, 10, 4)
    transform = Affine(0.2, 0, 1000.0, 0, -0.2, 2000.0)
    polygons = component_polygons(components, transform)
    assert len(polygons) == 1
    minx, miny, maxx, maxy = polygons[0].bounds
    assert minx == pytest.approx(1000 + 5 * 0.2)
    assert maxx == pytest.approx(1000 + 15 * 0.2)
    assert maxy == pytest.approx(2000 - 10 * 0.2)
    assert isinstance(components[0], FalsePositiveComponent)
