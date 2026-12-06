import pytest
import torch

from src.models.architectures import UNet
from src.models.factory import create_model


def _unet_config(**overrides) -> dict:
    config = {
        "architecture": "unet",
        "in_channels": 5,
        "out_channels": 1,
        "base_channels": 16,
        "dropout": 0.0,
    }
    config.update(overrides)
    return config


class TestUNetOutputIsProbability:
    def test_output_in_zero_one(self):
        model = UNet(in_channels=5, base_channels=16, dropout=0.0)
        out = model(torch.randn(2, 5, 64, 64) * 10)
        assert out.shape == (2, 1, 64, 64)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0

    def test_deep_supervision_heads_are_probabilities(self):
        model = UNet(in_channels=3, base_channels=8, dropout=0.0, deep_supervision=True)
        full, coarser = model.forward_scales(torch.randn(1, 3, 32, 32) * 10)
        for out in (full, *coarser):
            assert out.min().item() >= 0.0
            assert out.max().item() <= 1.0


class TestFactoryRejectsRemovedProximityKeys:
    @pytest.mark.parametrize("key, value", [
        ("proximity_max", 20),
        ("output_activation", "clamp"),
        ("sigmoid_temperature", 0.3),
    ])
    def test_removed_key_fails_fast(self, key, value):
        with pytest.raises(ValueError, match="removed proximity regression mode"):
            create_model(_unet_config(**{key: value}))

    def test_factory_output_is_probability(self):
        model = create_model(_unet_config())
        out = model(torch.randn(1, 5, 64, 64) * 5)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0
