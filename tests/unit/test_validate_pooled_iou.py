import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.trainer import validate


class _Identity(torch.nn.Module):
    def forward(self, x):
        return x


def _unbalanced_samples():
    # Sample 0: IoU 1.0 (one lobe pixel, perfect). Sample 1: IoU 0.0 (ten false positives).
    pred = torch.zeros(2, 1, 1, 10)
    target = torch.zeros(2, 1, 1, 10)
    pred[0, 0, 0, 0] = 1.0
    target[0, 0, 0, 0] = 1.0
    pred[1, 0, 0, :] = 0.9
    return pred, target


def _val_iou(batch_size: int) -> float:
    pred, target = _unbalanced_samples()
    loader = DataLoader(TensorDataset(pred, target), batch_size=batch_size)
    result = validate(
        _Identity(), loader, torch.nn.BCELoss(), torch.device("cpu"), epoch=1, iou_threshold=0.5,
    )
    return result.metrics["val_iou"]


def test_val_iou_does_not_depend_on_batch_size():
    assert _val_iou(batch_size=1) == pytest.approx(_val_iou(batch_size=2), abs=1e-9)


def test_val_iou_is_pooled_intersection_over_union():
    # Pooled: intersection 1 pixel, union 1 + 10 = 11 pixels.
    assert _val_iou(batch_size=2) == pytest.approx(1 / 11, abs=1e-9)
