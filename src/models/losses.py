"""
Binary segmentation losses. Inputs are sigmoid probabilities in [0, 1], targets are 0/1.
"""

import torch
import torch.nn as nn

EPS = 1e-7


class BCELossWithPosWeight(nn.Module):
    """BCE for probabilities in [0, 1] with extra weight on positive (lobe) pixels."""

    def __init__(self, pos_weight: float):
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.clamp(EPS, 1.0 - EPS)
        bce = -(target * torch.log(p) + (1.0 - target) * torch.log(1.0 - p))
        weight = torch.where(target >= 0.5, self.pos_weight, 1.0)
        return (bce * weight).mean()


class BCEWithLabelSmoothing(nn.Module):
    """BCE with optional label smoothing to reduce overfitting to hard 0/1 targets."""

    def __init__(self, smoothing: float = 0.0):
        super().__init__()
        self.smoothing = float(smoothing)
        self.bce = nn.BCELoss(reduction="mean")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.smoothing <= 0:
            return self.bce(pred, target)
        # target_smooth: 1 -> 1 - smoothing, 0 -> smoothing (e.g. 0.1 -> 0.9 and 0.1)
        target_smooth = target * (1.0 - self.smoothing) + (1.0 - target) * self.smoothing
        return self.bce(pred, target_smooth)


class SoftDiceLoss(nn.Module):
    """Differentiable soft Dice loss for probabilities."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.clamp(EPS, 1.0 - EPS)
        intersection = (p * target).sum()
        dice = (2.0 * intersection + self.smooth) / (p.sum() + target.sum() + self.smooth)
        return 1.0 - dice


class BCEPlusSoftDiceLoss(nn.Module):
    """Weighted BCE + soft Dice for binary segmentation."""

    def __init__(self, pos_weight: float, dice_lambda: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.bce = BCELossWithPosWeight(pos_weight)
        self.soft_dice = SoftDiceLoss(smooth=smooth)
        self.dice_lambda = float(dice_lambda)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(pred, target)
        soft_dice = self.soft_dice(pred, target)
        return (1.0 - self.dice_lambda) * bce + self.dice_lambda * soft_dice


class BCEPlusSoftIoULoss(nn.Module):
    """Unweighted BCE + soft IoU (Jaccard) loss for probabilities."""

    def __init__(self, iou_lambda: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.bce = nn.BCELoss()
        self.iou_lambda = float(iou_lambda)
        self.smooth = float(smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(pred, target)
        p = pred.clamp(EPS, 1.0 - EPS)
        intersection = (p * target).sum()
        union = p.sum() + target.sum() - intersection
        soft_iou = (intersection + self.smooth) / (union + self.smooth)
        return (1.0 - self.iou_lambda) * bce + self.iou_lambda * (1.0 - soft_iou)


class BinaryFocalBCELoss(nn.Module):
    """Sigmoid focal loss (Lin et al. 2017) for binary segmentation in [0, 1]."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.clamp(EPS, 1.0 - EPS)
        loss_pos = -self.alpha * ((1.0 - p) ** self.gamma) * torch.log(p)
        loss_neg = -(1.0 - self.alpha) * (p ** self.gamma) * torch.log(1.0 - p)
        return (target * loss_pos + (1.0 - target) * loss_neg).mean()


class BinaryACLLoss(nn.Module):
    """
    Gully-ERFNet-style ACL for binary sigmoid outputs: λ·soft Dice + (1−λ)·binary focal BCE.
    """

    def __init__(
        self,
        acl_lambda: float = 0.5,
        dice_smooth: float = 1e-6,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.acl_lambda = float(acl_lambda)
        self.soft_dice = SoftDiceLoss(smooth=dice_smooth)
        self.focal_bce = BinaryFocalBCELoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice = self.soft_dice(pred, target)
        focal = self.focal_bce(pred, target)
        return self.acl_lambda * dice + (1.0 - self.acl_lambda) * focal
