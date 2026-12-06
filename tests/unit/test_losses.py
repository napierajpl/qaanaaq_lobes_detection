import pytest
import torch
import torch.nn as nn

from src.models.losses import (
    BCELossWithPosWeight,
    BCEPlusSoftDiceLoss,
    BCEPlusSoftIoULoss,
    BCEWithLabelSmoothing,
    BinaryACLLoss,
    BinaryFocalBCELoss,
    SoftDiceLoss,
)


@pytest.fixture
def binary_pred():
    torch.manual_seed(42)
    return torch.rand(2, 1, 16, 16).clamp(0.02, 0.98)


@pytest.fixture
def binary_target():
    torch.manual_seed(99)
    return torch.rand(2, 1, 16, 16).round()


class TestBCEWithLabelSmoothing:
    def test_zero_smoothing_matches_plain_bce(self, binary_pred, binary_target):
        smooth = BCEWithLabelSmoothing(smoothing=0.0)(binary_pred, binary_target)
        plain = nn.BCELoss(reduction="mean")(binary_pred, binary_target)
        assert smooth.item() == pytest.approx(plain.item(), abs=1e-6)

    def test_smoothing_reduces_loss_on_confident_predictions(self):
        pred = torch.tensor([0.99, 0.01])
        target = torch.tensor([1.0, 0.0])
        no_smooth = BCEWithLabelSmoothing(smoothing=0.0)(pred, target)
        smoothed = BCEWithLabelSmoothing(smoothing=0.1)(pred, target)
        assert smoothed.item() > no_smooth.item()


class TestBCELossWithPosWeight:
    def test_positive_weight_raises_loss_on_missed_lobes(self):
        pred = torch.full((1, 1, 4, 4), 0.1)
        target = torch.ones(1, 1, 4, 4)
        light = BCELossWithPosWeight(pos_weight=1.0)(pred, target)
        heavy = BCELossWithPosWeight(pos_weight=5.0)(pred, target)
        assert heavy.item() == pytest.approx(5.0 * light.item(), rel=1e-5)


class TestSoftDiceLoss:
    def test_perfect_prediction_near_zero(self, binary_target):
        loss = SoftDiceLoss()(binary_target.clamp(0.01, 0.99), binary_target)
        assert loss.item() == pytest.approx(0.0, abs=0.02)

    def test_is_differentiable(self, binary_pred, binary_target):
        pred = binary_pred.clone().requires_grad_(True)
        SoftDiceLoss()(pred, binary_target).backward()
        assert pred.grad.abs().sum().item() > 0.0


class TestBCEPlusSoftDiceLoss:
    def test_lambda_zero_equals_weighted_bce(self, binary_pred, binary_target):
        combined = BCEPlusSoftDiceLoss(pos_weight=3.0, dice_lambda=0.0)(binary_pred, binary_target)
        bce = BCELossWithPosWeight(pos_weight=3.0)(binary_pred, binary_target)
        assert combined.item() == pytest.approx(bce.item(), rel=1e-6)


class TestBCEPlusSoftIoULoss:
    def test_perfect_prediction_low_loss(self, binary_target):
        pred = binary_target.clamp(0.001, 0.999)
        loss = BCEPlusSoftIoULoss(iou_lambda=1.0)(pred, binary_target)
        assert loss.item() < 0.01


class TestBinaryFocalBCELoss:
    def test_easy_examples_are_down_weighted(self):
        target = torch.ones(1, 1, 2, 2)
        easy = BinaryFocalBCELoss(alpha=0.75, gamma=2.0)(torch.full_like(target, 0.95), target)
        hard = BinaryFocalBCELoss(alpha=0.75, gamma=2.0)(torch.full_like(target, 0.55), target)
        assert easy.item() < hard.item()


class TestBinaryACLLoss:
    def test_lambda_blend(self, binary_pred, binary_target):
        dice_only = BinaryACLLoss(acl_lambda=1.0)(binary_pred, binary_target)
        focal_only = BinaryACLLoss(acl_lambda=0.0)(binary_pred, binary_target)
        mixed = BinaryACLLoss(acl_lambda=0.5)(binary_pred, binary_target)
        expected = 0.5 * dice_only.item() + 0.5 * focal_only.item()
        assert mixed.item() == pytest.approx(expected, rel=1e-4)

    def test_gradients_flow_below_threshold(self):
        pred = torch.full((1, 1, 4, 4), 0.35, requires_grad=True)
        target = torch.zeros(1, 1, 4, 4)
        target[:, :, 1:3, 1:3] = 1.0
        BinaryACLLoss()(pred, target).backward()
        assert pred.grad.abs().sum().item() > 0.0

    def test_perfect_match_low_loss(self):
        target = torch.zeros(1, 1, 8, 8)
        target[:, :, 2:6, 2:6] = 1.0
        loss = BinaryACLLoss()(target.clone(), target)
        assert loss.item() < 0.05
