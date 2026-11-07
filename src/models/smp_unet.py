"""U-Net with an ImageNet-pretrained encoder from segmentation_models_pytorch."""

import logging

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from src.models.architectures import _bound_proximity

logger = logging.getLogger(__name__)


class SmpUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        encoder_name: str = "resnet34",
        pretrained: bool = True,
        freeze_encoder: bool = False,
        decoder_dropout: float = 0.0,
        proximity_max: float = 0,
        output_activation: str = "clamp",
        sigmoid_temperature: float = 0.3,
    ):
        super().__init__()
        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet" if pretrained else None,
            in_channels=in_channels,
            classes=out_channels,
            activation=None,
        )
        self.dropout = nn.Dropout2d(decoder_dropout) if decoder_dropout > 0 else nn.Identity()
        self.proximity_max = proximity_max
        self.output_activation = (output_activation or "clamp").lower()
        self.sigmoid_temperature = sigmoid_temperature
        if freeze_encoder:
            self._set_encoder_trainable(False)
            logger.info("SmpUNet encoder %s frozen", encoder_name)

    def _set_encoder_trainable(self, trainable: bool) -> None:
        for param in self.net.encoder.parameters():
            param.requires_grad = trainable

    def unfreeze_encoder(self) -> None:
        self._set_encoder_trainable(True)
        logger.info("SmpUNet encoder unfrozen")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net.encoder(x)
        decoded = self.dropout(self.net.decoder(features))
        logits = self.net.segmentation_head(decoded)
        if self.proximity_max > 0:
            return _bound_proximity(logits, self.proximity_max, self.output_activation, self.sigmoid_temperature)
        return logits
