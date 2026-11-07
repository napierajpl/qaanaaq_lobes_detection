"""Connected predicted components with no labelled line nearby, for manual review."""

from dataclasses import dataclass
from typing import List

import numpy as np
from affine import Affine
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from src.evaluation.line_metrics import label_line_mask


@dataclass
class FalsePositiveComponent:
    label: int
    mask: np.ndarray
    area_px: int
    mean_prob: float
    max_prob: float
    min_distance_px: float


def _distance_to_label(proximity: np.ndarray) -> np.ndarray:
    line = label_line_mask(proximity)
    if not line.any():
        return np.full(proximity.shape, np.inf)
    return ndimage.distance_transform_edt(~line)


def find_unlabelled_components(
    prob: np.ndarray,
    proximity: np.ndarray,
    threshold: float,
    min_distance_px: float,
    min_area_px: int,
) -> List[FalsePositiveComponent]:
    labels, n = ndimage.label(prob >= threshold)
    distance = _distance_to_label(proximity)
    found: List[FalsePositiveComponent] = []
    for label in range(1, n + 1):
        mask = labels == label
        area = int(mask.sum())
        if area < min_area_px:
            continue
        min_distance = float(distance[mask].min())
        if min_distance <= min_distance_px:
            continue
        found.append(FalsePositiveComponent(
            label, mask, area, float(prob[mask].mean()), float(prob[mask].max()), min_distance,
        ))
    return found


def component_polygons(components: List[FalsePositiveComponent], transform: Affine) -> List[BaseGeometry]:
    polygons = []
    for comp in components:
        pieces = [
            shape(geom) for geom, value in
            features.shapes(comp.mask.astype(np.uint8), mask=comp.mask, transform=transform)
            if value == 1
        ]
        polygons.append(unary_union(pieces))
    return polygons
