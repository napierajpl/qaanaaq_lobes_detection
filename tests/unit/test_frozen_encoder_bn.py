import pytest
import torch

pytest.importorskip("segmentation_models_pytorch")

from src.models.factory import create_model  # noqa: E402


def _frozen_smp_model():
    return create_model({
        "architecture": "smp_unet",
        "in_channels": 3,
        "out_channels": 1,
        "encoder": {"name": "resnet18", "pretrained": False, "freeze_encoder": True},
    })


def _first_encoder_bn(model):
    return next(m for m in model.net.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d))


def test_frozen_encoder_batchnorm_running_stats_do_not_move():
    model = _frozen_smp_model()
    model.train()
    bn = _first_encoder_bn(model)
    before = bn.running_mean.clone()
    model(torch.randn(4, 3, 64, 64) * 5 + 3)
    assert torch.equal(before, bn.running_mean)


def test_decoder_batchnorm_still_trains_when_encoder_frozen():
    model = _frozen_smp_model()
    model.train()
    decoder_bn = next(m for m in model.net.decoder.modules() if isinstance(m, torch.nn.BatchNorm2d))
    assert decoder_bn.training


def test_unfrozen_encoder_batchnorm_updates():
    model = _frozen_smp_model()
    model.unfreeze_encoder()
    model.train()
    bn = _first_encoder_bn(model)
    before = bn.running_mean.clone()
    model(torch.randn(4, 3, 64, 64) * 5 + 3)
    assert not torch.equal(before, bn.running_mean)
