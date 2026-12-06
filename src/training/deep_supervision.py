import torch
import torch.nn as nn
import torch.nn.functional as F


def _target_at_resolution(target: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if target.ndim != 4:
        raise ValueError(f"target must be NCHW, got {tuple(target.shape)}")
    if target.shape[-2:] == size:
        return target
    return F.interpolate(target, size=size, mode="nearest")


def wrap_criterion(base: nn.Module, model: nn.Module) -> nn.Module:
    if not getattr(model, "deep_supervision", False):
        return base
    return DeepSupervisionLoss(base, tuple(model.supervision_weights))


class DeepSupervisionLoss(nn.Module):
    def __init__(self, base: nn.Module, weights: tuple[float, ...]):
        super().__init__()
        self.base = base
        self.weights = tuple(float(weight) for weight in weights)
        if not self.weights:
            raise ValueError("deep supervision weights must not be empty")
        if any(weight < 0 for weight in self.weights):
            raise ValueError("deep supervision weights must be non-negative")

    def forward(self, prediction, target: torch.Tensor) -> torch.Tensor:
        if isinstance(prediction, torch.Tensor):
            return self.base(prediction, target)
        full, coarser = prediction
        maps = (full, *coarser)
        if len(maps) != len(self.weights):
            raise ValueError(
                f"expected {len(self.weights)} supervision maps, got {len(maps)}"
            )
        total = torch.zeros((), device=full.device, dtype=full.dtype)
        for weight, pred in zip(self.weights, maps):
            sized = _target_at_resolution(target, pred.shape[-2:])
            total = total + weight * self.base(pred, sized)
        return total
