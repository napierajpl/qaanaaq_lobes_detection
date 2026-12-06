"""
Factory for binary segmentation losses from training config.
"""

import logging
from typing import Any, Callable, Dict

import torch.nn as nn

from src.models.losses import (
    BCELossWithPosWeight,
    BCEPlusSoftDiceLoss,
    BCEPlusSoftIoULoss,
    BCEWithLabelSmoothing,
    BinaryACLLoss,
)

logger = logging.getLogger(__name__)


def _create_bce(config: Dict[str, Any]) -> nn.Module:
    smoothing = float(config.get("bce_label_smoothing") or 0.0)
    pos_weight = config.get("bce_pos_weight")
    if pos_weight is not None and smoothing > 0:
        raise ValueError("Use either bce_pos_weight or bce_label_smoothing, not both.")
    if pos_weight is not None:
        return BCELossWithPosWeight(pos_weight=float(pos_weight))
    if smoothing > 0:
        return BCEWithLabelSmoothing(smoothing=smoothing)
    return nn.BCELoss()


def _create_bce_dice(config: Dict[str, Any]) -> nn.Module:
    pos_weight = config.get("bce_pos_weight")
    if pos_weight is None:
        raise ValueError("bce_dice requires training.bce_pos_weight (e.g. 5.0).")
    return BCEPlusSoftDiceLoss(
        pos_weight=float(pos_weight),
        dice_lambda=float(config.get("bce_dice_lambda", 0.5)),
    )


def _create_bce_soft_iou(config: Dict[str, Any]) -> nn.Module:
    return BCEPlusSoftIoULoss(iou_lambda=float(config.get("bce_iou_lambda", 0.5)))


def _create_acl_v2(config: Dict[str, Any]) -> nn.Module:
    return BinaryACLLoss(
        acl_lambda=float(config.get("acl_lambda", 0.5)),
        focal_alpha=float(config.get("focal_alpha", 0.75)),
        focal_gamma=float(config.get("focal_gamma", 2.0)),
    )


_LOSS_REGISTRY: Dict[str, Callable[[Dict[str, Any]], nn.Module]] = {
    "bce": _create_bce,
    "bce_dice": _create_bce_dice,
    "bce_soft_iou": _create_bce_soft_iou,
    "acl_v2": _create_acl_v2,
}


def _describe_bce(config: Dict[str, Any]) -> str:
    if config.get("bce_pos_weight") is not None:
        return f"BCELossWithPosWeight(pos_weight={config.get('bce_pos_weight')})"
    smoothing = float(config.get("bce_label_smoothing") or 0.0)
    if smoothing > 0:
        return f"BCEWithLabelSmoothing(smoothing={smoothing})"
    return "BCELoss"


def _describe_bce_dice(config: Dict[str, Any]) -> str:
    return (
        f"BCEPlusSoftDiceLoss(pos_weight={config.get('bce_pos_weight')}, "
        f"dice_lambda={config.get('bce_dice_lambda', 0.5)})"
    )


def _describe_bce_soft_iou(config: Dict[str, Any]) -> str:
    return f"BCEPlusSoftIoULoss(iou_lambda={config.get('bce_iou_lambda', 0.5)})"


def _describe_acl_v2(config: Dict[str, Any]) -> str:
    return (
        f"BinaryACLLoss(acl_lambda={config.get('acl_lambda', 0.5)}, "
        f"focal_alpha={config.get('focal_alpha', 0.75)}, "
        f"focal_gamma={config.get('focal_gamma', 2.0)})"
    )


_DESCRIPTIONS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "bce": _describe_bce,
    "bce_dice": _describe_bce_dice,
    "bce_soft_iou": _describe_bce_soft_iou,
    "acl_v2": _describe_acl_v2,
}


def _loss_name(training_config: Dict[str, Any]) -> str:
    name = training_config.get("loss_function")
    if not name:
        raise ValueError("training_config must contain 'loss_function'")
    name = str(name).strip().lower()
    if name not in _LOSS_REGISTRY:
        raise ValueError(
            f"Unknown loss function: {name}. Supported: {list(_LOSS_REGISTRY.keys())}"
        )
    return name


def criterion_description(training_config: Dict[str, Any]) -> str:
    return _DESCRIPTIONS[_loss_name(training_config)](training_config)


def create_criterion(training_config: Dict[str, Any]) -> nn.Module:
    """Create the binary loss named by training_config["loss_function"]."""
    name = _loss_name(training_config)
    criterion = _LOSS_REGISTRY[name](training_config)
    logger.info("Using %s", criterion_description(training_config))
    return criterion
