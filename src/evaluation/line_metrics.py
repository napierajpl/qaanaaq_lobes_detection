"""Tolerance-based line metrics for lobe fronts.

The label is a digitised line (proximity core). The prediction band is thinned
to a centreline. A line pixel counts as matched when the other line passes
within ``tolerance`` pixels of it. Precision is the matched share of predicted
line pixels (correctness), recall the matched share of label line pixels
(completeness). Counts add across tiles, so aggregates are pixel-weighted.
"""

from dataclasses import dataclass, field
from typing import Dict, Sequence

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

LINE_CORE_VALUE = 20.0
BORDER_PAD_PX = 24


def label_line_mask(proximity: np.ndarray, core_value: float = LINE_CORE_VALUE) -> np.ndarray:
    return proximity >= core_value


def prediction_centerline(prob: np.ndarray, threshold: float,
                          border_pad_px: int = BORDER_PAD_PX) -> np.ndarray:
    """Skeletonise the band; reflect-pad first so lines crossing the tile edge keep their ends."""
    padded = np.pad(prob >= threshold, border_pad_px, mode="reflect")
    skeleton = skeletonize(padded)
    return skeleton[border_pad_px:-border_pad_px, border_pad_px:-border_pad_px]


def _within(distance_source: np.ndarray, query: np.ndarray, tolerance: int) -> int:
    if not distance_source.any():
        return 0
    distance = ndimage.distance_transform_edt(~distance_source)
    return int((distance[query] <= tolerance).sum())


@dataclass
class LineMatchCounts:
    tolerances_px: Sequence[int]
    n_label_px: int = 0
    n_pred_px: int = 0
    label_matched: Dict[int, int] = field(default_factory=dict)
    pred_matched: Dict[int, int] = field(default_factory=dict)

    @classmethod
    def empty(cls, tolerances_px: Sequence[int]) -> "LineMatchCounts":
        tolerances = tuple(tolerances_px)
        return cls(tolerances, 0, 0, {t: 0 for t in tolerances}, {t: 0 for t in tolerances})

    def add(self, other: "LineMatchCounts") -> None:
        self.n_label_px += other.n_label_px
        self.n_pred_px += other.n_pred_px
        for t in self.tolerances_px:
            self.label_matched[t] += other.label_matched[t]
            self.pred_matched[t] += other.pred_matched[t]

    def recall(self, tolerance: int) -> float:
        return self.label_matched[tolerance] / self.n_label_px if self.n_label_px else float("nan")

    def precision(self, tolerance: int) -> float:
        return self.pred_matched[tolerance] / self.n_pred_px if self.n_pred_px else float("nan")

    def f1(self, tolerance: int) -> float:
        p, r = self.precision(tolerance), self.recall(tolerance)
        if np.isnan(p) or np.isnan(r) or p + r == 0:
            return float("nan")
        return 2 * p * r / (p + r)

    def as_table(self) -> Dict[int, Dict[str, float]]:
        return {
            t: {"precision": self.precision(t), "recall": self.recall(t), "f1": self.f1(t)}
            for t in self.tolerances_px
        }


def match_lines(pred_line: np.ndarray, label_line: np.ndarray,
                tolerances_px: Sequence[int]) -> LineMatchCounts:
    counts = LineMatchCounts.empty(tolerances_px)
    counts.n_label_px = int(label_line.sum())
    counts.n_pred_px = int(pred_line.sum())
    for t in counts.tolerances_px:
        counts.label_matched[t] = _within(pred_line, label_line, t)
        counts.pred_matched[t] = _within(label_line, pred_line, t)
    return counts
