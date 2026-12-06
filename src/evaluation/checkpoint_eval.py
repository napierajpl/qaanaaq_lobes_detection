"""Run a binary checkpoint over a tile list and collect IoU and line-tolerance metrics."""

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from skimage.morphology import remove_small_holes, remove_small_objects

from src.evaluation.line_metrics import (
    LineMatchCounts,
    label_line_mask,
    match_lines,
    prediction_centerline,
)


@dataclass
class IoUCounts:
    intersection: int = 0
    union: int = 0
    per_tile: List[float] = field(default_factory=list)

    def add(self, pred: np.ndarray, target: np.ndarray) -> None:
        inter = int((pred & target).sum())
        union = int((pred | target).sum())
        self.intersection += inter
        self.union += union
        self.per_tile.append(inter / union if union else 1.0)

    def pooled(self) -> float:
        return self.intersection / self.union if self.union else float("nan")

    def mean_per_tile(self) -> float:
        return float(np.mean(self.per_tile)) if self.per_tile else float("nan")


@dataclass
class GroupMetrics:
    iou: IoUCounts
    lines: LineMatchCounts
    n_tiles: int = 0
    pred_positive_px: int = 0
    target_positive_px: int = 0
    total_px: int = 0

    @classmethod
    def empty(cls, tolerances_px: Sequence[int]) -> "GroupMetrics":
        return cls(IoUCounts(), LineMatchCounts.empty(tolerances_px))

    def add_tile(self, pred_mask: np.ndarray, target_mask: np.ndarray, lines: LineMatchCounts) -> None:
        self.iou.add(pred_mask, target_mask)
        self.lines.add(lines)
        self.n_tiles += 1
        self.pred_positive_px += int(pred_mask.sum())
        self.target_positive_px += int(target_mask.sum())
        self.total_px += pred_mask.size


@dataclass(frozen=True)
class EvalOptions:
    threshold: float = 0.5
    binary_threshold: float = 1.0
    tolerances_px: Tuple[int, ...] = (5, 10, 15)
    min_object_px: int = 0
    min_hole_px: int = 0


def clean_mask(mask: np.ndarray, min_object_px: int, min_hole_px: int) -> np.ndarray:
    # skimage >= 0.26: `max_size` removes components <= max_size, so "smaller than N" is N - 1.
    if min_object_px > 0:
        mask = remove_small_objects(mask, max_size=min_object_px - 1)
    if min_hole_px > 0:
        mask = remove_small_holes(mask, max_size=min_hole_px - 1)
    return mask


class MeanEnsemble(torch.nn.Module):
    """Average the probabilities of several binary models."""

    def __init__(self, models: Sequence[torch.nn.Module]):
        super().__init__()
        if not models:
            raise ValueError("MeanEnsemble needs at least one model")
        self.members = torch.nn.ModuleList(list(models))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members]).mean(dim=0)


def predict_tiles(
    model: torch.nn.Module, dataset, device: torch.device, batch_size: int = 4,
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    index = 0
    model.eval()
    with torch.no_grad():
        for features, targets in loader:
            probs = model(features.to(device)).cpu().numpy()[:, 0]
            proximity = targets.numpy()[:, 0]
            for prob, prox in zip(probs, proximity):
                yield index, prob, prox
                index += 1


TilePrediction = Tuple[dict, np.ndarray, np.ndarray]


def restrict_to_tile_ids(tiles: Sequence[dict], tile_ids: Set[str]) -> List[dict]:
    kept = [t for t in tiles if t["tile_id"] in tile_ids]
    if not kept:
        raise ValueError(f"None of the {len(tile_ids)} requested tile ids are in the {len(tiles)} evaluated tiles.")
    return kept


def collect_predictions(
    model: torch.nn.Module, dataset, tiles: List[dict], device: torch.device,
) -> List[TilePrediction]:
    return [(tiles[index], prob, proximity) for index, prob, proximity in predict_tiles(model, dataset, device)]


def score_predictions(predictions: Sequence[TilePrediction], options: EvalOptions) -> Dict[str, GroupMetrics]:
    groups: Dict[str, GroupMetrics] = {"all": GroupMetrics.empty(options.tolerances_px)}
    for tile, prob, proximity in predictions:
        pred_mask = clean_mask(prob >= options.threshold, options.min_object_px, options.min_hole_px)
        target_mask = proximity >= options.binary_threshold
        lines = match_lines(
            prediction_centerline(pred_mask.astype(np.float32), 0.5),
            label_line_mask(proximity),
            options.tolerances_px,
        )
        illumination = str(tile.get("illumination", "unknown"))
        groups.setdefault(illumination, GroupMetrics.empty(options.tolerances_px))
        for key in ("all", illumination):
            groups[key].add_tile(pred_mask, target_mask, lines)
    return groups


def evaluate_tiles(
    model: torch.nn.Module,
    dataset,
    tiles: List[dict],
    device: torch.device,
    options: EvalOptions,
    probability_sink: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, GroupMetrics]:
    predictions = collect_predictions(model, dataset, tiles, device)
    if probability_sink is not None:
        probability_sink.update({tile["tile_id"]: prob for tile, prob, _ in predictions})
    return score_predictions(predictions, options)


def format_group_table(groups: Dict[str, GroupMetrics], px_per_m: float = 5.0) -> str:
    tolerances = next(iter(groups.values())).lines.tolerances_px
    header = ["group", "tiles", "IoU(tile)", "IoU(pool)", "pred%", "tgt%"]
    header += [f"P@{t / px_per_m:g}m" for t in tolerances] + [f"R@{t / px_per_m:g}m" for t in tolerances]
    header += [f"F1@{t / px_per_m:g}m" for t in tolerances]
    rows = [header]
    for name, g in groups.items():
        row = [name, str(g.n_tiles), f"{g.iou.mean_per_tile():.3f}", f"{g.iou.pooled():.3f}",
               f"{100 * g.pred_positive_px / max(g.total_px, 1):.2f}",
               f"{100 * g.target_positive_px / max(g.total_px, 1):.2f}"]
        row += [f"{g.lines.precision(t):.3f}" for t in tolerances]
        row += [f"{g.lines.recall(t):.3f}" for t in tolerances]
        row += [f"{g.lines.f1(t):.3f}" for t in tolerances]
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in rows)
