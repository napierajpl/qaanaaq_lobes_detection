import pytest
import torch

pytest.importorskip("segmentation_models_pytorch")

from src.models.factory import create_model  # noqa: E402
from src.models.smp_unet import SmpUNet  # noqa: E402


def _config(**overrides):
    config = {
        "architecture": "smp_unet",
        "in_channels": 3,
        "out_channels": 1,
        "proximity_max": 1,
        "output_activation": "sigmoid",
        "encoder": {"name": "resnet18", "pretrained": False, "freeze_encoder": False},
    }
    config.update(overrides)
    return config


def test_factory_builds_smp_unet_with_sigmoid_output():
    model = create_model(_config())
    assert isinstance(model, SmpUNet)
    out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 1, 64, 64)
    assert out.min() >= 0 and out.max() <= 1


def test_frozen_encoder_can_be_unfrozen():
    model = create_model(_config(encoder={"name": "resnet18", "pretrained": False, "freeze_encoder": True}))
    assert not any(p.requires_grad for p in model.net.encoder.parameters())
    assert any(p.requires_grad for p in model.net.decoder.parameters())
    model.unfreeze_encoder()
    assert all(p.requires_grad for p in model.net.encoder.parameters())


def test_unknown_encoder_name_fails_fast():
    with pytest.raises(ValueError):
        create_model(_config(encoder={"name": "not_an_encoder", "pretrained": False}))
