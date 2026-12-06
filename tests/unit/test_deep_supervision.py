import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.architectures import UNet
from src.training.deep_supervision import DeepSupervisionLoss, wrap_criterion
from src.training.trainer import train_one_epoch


class _MeanAbsError(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred - target).abs().mean()


def test_tensor_prediction_uses_the_base_loss_only():
    loss_fn = DeepSupervisionLoss(_MeanAbsError(), (0.4, 0.3, 0.2, 0.1))
    pred = torch.zeros(1, 1, 4, 4)
    target = torch.ones(1, 1, 4, 4)
    assert loss_fn(pred, target).item() == pytest.approx(1.0)


def test_weights_scale_each_decoder_level():
    loss_fn = DeepSupervisionLoss(_MeanAbsError(), (0.4, 0.3, 0.2, 0.1))
    target = torch.ones(1, 1, 8, 8)
    full = torch.zeros(1, 1, 8, 8)
    half = torch.zeros(1, 1, 4, 4)
    quarter = torch.zeros(1, 1, 2, 2)
    eighth = torch.full((1, 1, 1, 1), 0.5)
    loss = loss_fn((full, (half, quarter, eighth)), target)
    assert loss.item() == pytest.approx(0.95)


def test_coarse_target_keeps_the_nearest_positive_pixel():
    loss_fn = DeepSupervisionLoss(_MeanAbsError(), (0.4, 0.6))
    target = torch.zeros(1, 1, 2, 2)
    target[0, 0, 0, 0] = 1.0
    full = target.clone()
    coarse = torch.ones(1, 1, 1, 1)
    loss = loss_fn((full, (coarse,)), target)
    assert loss.item() == pytest.approx(0.0)


def test_wrap_leaves_the_base_loss_when_supervision_is_off():
    base = _MeanAbsError()
    model = UNet(in_channels=3, base_channels=4, dropout=0.0)
    assert wrap_criterion(base, model) is base


def test_train_step_updates_a_coarse_decoder_head():
    torch.manual_seed(0)
    model = UNet(
        in_channels=3,
        out_channels=1,
        base_channels=4,
        dropout=0.0,
        deep_supervision=True,
    )
    before = model.aux_heads[-1].weight.detach().clone()
    criterion = wrap_criterion(_MeanAbsError(), model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    features = torch.rand(2, 3, 32, 32)
    targets = torch.zeros(2, 1, 32, 32)
    targets[:, :, 8:16, 8:16] = 1.0
    loader = DataLoader(TensorDataset(features, targets), batch_size=2)
    train_one_epoch(model, loader, criterion, optimizer, torch.device("cpu"), epoch=1)
    assert not torch.allclose(before, model.aux_heads[-1].weight.detach())


def test_rejects_a_weight_count_that_does_not_match_the_maps():
    loss_fn = DeepSupervisionLoss(_MeanAbsError(), (0.4, 0.6))
    target = torch.ones(1, 1, 4, 4)
    full = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="2"):
        loss_fn((full, ()), target)
