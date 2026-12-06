import pytest
import torch

from src.models.architectures import UNet
from src.models.factory import create_model


def _model() -> UNet:
    return UNet(
        in_channels=3,
        out_channels=1,
        base_channels=4,
        dropout=0.0,
        deep_supervision=True,
    )


def test_forward_stays_a_full_resolution_map():
    model = _model()
    out = model(torch.rand(1, 3, 32, 32))
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 1, 32, 32)


def test_scales_follow_the_decoder_resolutions():
    model = _model()
    full, coarser = model.forward_scales(torch.rand(1, 3, 32, 32))
    assert full.shape == (1, 1, 32, 32)
    assert [tuple(pred.shape[-2:]) for pred in coarser] == [(16, 16), (8, 8), (4, 4)]


def test_coarse_loss_reaches_the_deepest_aux_head():
    model = _model()
    full, coarser = model.forward_scales(torch.rand(1, 3, 32, 32))
    coarser[-1].sum().backward()
    assert model.aux_heads[-1].weight.grad is not None
    assert model.aux_heads[-1].weight.grad.abs().sum().item() > 0
    assert full.grad_fn is not None
    assert model.final_conv.weight.grad is None


def test_factory_enables_deep_supervision_on_the_plain_unet():
    model = create_model({
        "architecture": "unet",
        "in_channels": 3,
        "base_channels": 4,
        "deep_supervision": True,
        "deep_supervision_weights": [0.5, 0.2, 0.2, 0.1],
    })
    assert model.deep_supervision is True
    assert model.supervision_weights == (0.5, 0.2, 0.2, 0.1)


def test_factory_rejects_deep_supervision_for_other_architectures():
    with pytest.raises(ValueError, match="unet"):
        create_model({
            "architecture": "smp_unet",
            "in_channels": 3,
            "deep_supervision": True,
        })


def test_forward_scales_requires_deep_supervision():
    model = UNet(in_channels=3, base_channels=4, dropout=0.0)
    with pytest.raises(ValueError, match="deep_supervision"):
        model.forward_scales(torch.rand(1, 3, 32, 32))
