import pytest
import torch
import torch.nn as nn

from src.training.loss_factory import _LOSS_REGISTRY, create_criterion, criterion_description

SUPPORTED_LOSS_NAMES = list(_LOSS_REGISTRY.keys())
REMOVED_REGRESSION_LOSSES = [
    "smooth_l1", "weighted_smooth_l1", "dice", "iou", "soft_iou",
    "encouragement", "focal", "combined", "acl",
]


def _config(loss_name: str) -> dict:
    config = {"loss_function": loss_name}
    if loss_name == "bce_dice":
        config["bce_pos_weight"] = 5.0
    return config


def _binary_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    pred = torch.rand(2, 1, 8, 8).clamp(0.05, 0.95).requires_grad_(True)
    target = (torch.rand(2, 1, 8, 8) > 0.7).float()
    return pred, target


def test_registry_holds_only_binary_losses():
    assert set(SUPPORTED_LOSS_NAMES) == {"bce", "bce_dice", "bce_soft_iou", "acl_v2"}


@pytest.mark.parametrize("loss_name", SUPPORTED_LOSS_NAMES)
def test_loss_is_a_non_negative_scalar(loss_name):
    pred, target = _binary_batch()
    loss = create_criterion(_config(loss_name))(pred, target)
    assert loss.dim() == 0
    assert loss.item() >= 0.0


@pytest.mark.parametrize("loss_name", SUPPORTED_LOSS_NAMES)
def test_loss_gives_a_gradient(loss_name):
    pred, target = _binary_batch()
    create_criterion(_config(loss_name))(pred, target).backward()
    assert pred.grad is not None
    assert pred.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("loss_name", SUPPORTED_LOSS_NAMES)
def test_description_names_the_loss_class(loss_name):
    config = _config(loss_name)
    criterion = create_criterion(config)
    assert type(criterion).__name__ in criterion_description(config)


@pytest.mark.parametrize("loss_name", REMOVED_REGRESSION_LOSSES)
def test_removed_regression_losses_are_rejected(loss_name):
    with pytest.raises(ValueError, match="Unknown loss function"):
        create_criterion({"loss_function": loss_name})


def test_missing_loss_function_raises():
    with pytest.raises(ValueError, match="must contain 'loss_function'"):
        create_criterion({})


def test_bce_without_smoothing():
    criterion = create_criterion({"loss_function": "bce", "bce_label_smoothing": 0.0})
    assert isinstance(criterion, nn.BCELoss)


def test_bce_with_smoothing():
    from src.models.losses import BCEWithLabelSmoothing

    criterion = create_criterion({"loss_function": "bce", "bce_label_smoothing": 0.1})
    assert isinstance(criterion, BCEWithLabelSmoothing)


def test_bce_with_pos_weight():
    from src.models.losses import BCELossWithPosWeight

    criterion = create_criterion({"loss_function": "bce", "bce_pos_weight": 5.0})
    assert isinstance(criterion, BCELossWithPosWeight)


def test_bce_rejects_pos_weight_with_smoothing():
    config = {"loss_function": "bce", "bce_pos_weight": 5.0, "bce_label_smoothing": 0.1}
    with pytest.raises(ValueError, match="not both"):
        create_criterion(config)


def test_bce_dice_requires_pos_weight():
    with pytest.raises(ValueError, match="bce_pos_weight"):
        create_criterion({"loss_function": "bce_dice"})


def test_bce_soft_iou_uses_unweighted_bce_and_the_union():
    from src.models.losses import BCEPlusSoftIoULoss

    criterion = create_criterion({"loss_function": "bce_soft_iou", "bce_iou_lambda": 1.0})
    assert isinstance(criterion, BCEPlusSoftIoULoss)
    assert isinstance(criterion.bce, nn.BCELoss)
    target = torch.zeros(1, 1, 4, 4)
    target[0, 0, 0, 0] = 1.0
    pred = torch.full_like(target, 0.9)
    intersection = 0.9
    union = 0.9 * 16 + 1.0 - intersection
    assert criterion(pred, target).item() == pytest.approx(1.0 - intersection / union, abs=1e-4)


def test_acl_v2_is_binary_acl():
    from src.models.losses import BinaryACLLoss

    config = {"loss_function": "acl_v2", "acl_lambda": 0.5, "focal_alpha": 0.75, "focal_gamma": 2.0}
    assert isinstance(create_criterion(config), BinaryACLLoss)
