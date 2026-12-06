"""
Evaluation metrics for model performance.
"""

from typing import List

import torch


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute Mean Absolute Error.

    Args:
        pred: Predicted values
        target: Target values

    Returns:
        MAE value
    """
    return torch.mean(torch.abs(pred - target)).item()


def compute_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute Root Mean Squared Error.

    Args:
        pred: Predicted values
        target: Target values

    Returns:
        RMSE value
    """
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 5.0) -> float:
    """
    Compute Intersection over Union for lobe pixels.

    Args:
        pred: Predicted values
        target: Target values
        threshold: Threshold to consider as lobe (default: 5.0)

    Returns:
        IoU value
    """
    pred_binary = (pred >= threshold).float()
    target_binary = (target >= threshold).float()

    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return (intersection / union).item()


def intersection_and_union(pred: torch.Tensor, target: torch.Tensor, threshold: float) -> tuple[int, int]:
    """Pixel counts of the lobe mask (pred and target >= threshold) for pooling across batches."""
    pred_binary = pred >= threshold
    target_binary = target >= threshold
    intersection = int((pred_binary & target_binary).sum().item())
    union = int((pred_binary | target_binary).sum().item())
    return intersection, union


def pooled_iou(intersection: int, union: int) -> float:
    """Same empty-union convention as compute_iou: both empty -> 1.0, else 0.0."""
    if union == 0:
        return 1.0
    return intersection / union


def compute_iou_per_sample(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 5.0,
) -> List[float]:
    """Per-sample IoU. Same convention as compute_iou: empty union -> 1.0 if both empty else 0.0."""
    if pred.dim() < 2:
        return [compute_iou(pred, target, threshold=threshold)]
    pred_binary = (pred >= threshold).float()
    target_binary = (target >= threshold).float()
    spatial_dims = tuple(range(1, pred_binary.dim()))
    intersection = (pred_binary * target_binary).sum(dim=spatial_dims)
    union = pred_binary.sum(dim=spatial_dims) + target_binary.sum(dim=spatial_dims) - intersection
    out: List[float] = []
    for i in range(pred_binary.shape[0]):
        u = union[i].item()
        if u == 0:
            out.append(1.0 if intersection[i].item() == 0 else 0.0)
        else:
            out.append((intersection[i] / union[i]).item())
    return out
