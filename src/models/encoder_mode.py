"""Keep a frozen encoder in eval mode so its BatchNorm running statistics stay fixed."""

import torch.nn as nn


def encoder_is_frozen(encoder: nn.Module) -> bool:
    return all(not param.requires_grad for param in encoder.parameters())


def encoder_eval_if_frozen(encoder: nn.Module, mode: bool) -> None:
    if mode and encoder_is_frozen(encoder):
        encoder.eval()
