"""
Model factory for binary lobe segmentation architectures.
"""
import logging
from typing import Dict, Any
import torch.nn as nn

from src.models.architectures import SUPERVISION_WEIGHTS, UNet

logger = logging.getLogger(__name__)

SUPPORTED_ARCHITECTURES = ("unet", "satlaspretrain_unet", "smp_unet")
REMOVED_PROXIMITY_KEYS = ("proximity_max", "output_activation", "sigmoid_temperature")


def _reject_removed_keys(config: Dict[str, Any]) -> None:
    present = [key for key in REMOVED_PROXIMITY_KEYS if key in config]
    if present:
        raise ValueError(
            f"Model config keys {present} belonged to the removed proximity regression mode. "
            "Delete them; models always output sigmoid probabilities."
        )


def _create_smp_unet(config: Dict[str, Any]) -> nn.Module:
    import segmentation_models_pytorch as smp

    from src.models.smp_unet import SmpUNet

    encoder_config = config.get("encoder", {})
    encoder_name = encoder_config.get("name", "resnet34")
    if encoder_name not in smp.encoders.get_encoder_names():
        raise ValueError(f"Unknown smp encoder name: {encoder_name}")
    logger.info(
        "Creating smp U-Net (encoder=%s, pretrained=%s, frozen=%s)",
        encoder_name, encoder_config.get("pretrained", True), encoder_config.get("freeze_encoder", False),
    )
    return SmpUNet(
        in_channels=config.get("in_channels", 5),
        out_channels=config.get("out_channels", 1),
        encoder_name=encoder_name,
        pretrained=bool(encoder_config.get("pretrained", True)),
        freeze_encoder=bool(encoder_config.get("freeze_encoder", False)),
        decoder_dropout=float(config.get("decoder_dropout", 0.0)),
    )


def _create_plain_unet(config: Dict[str, Any]) -> nn.Module:
    logger.info(
        "Creating baseline UNet architecture (use_se=%s, use_ppm=%s)",
        bool(config.get("use_se", False)),
        bool(config.get("use_ppm", False)),
    )
    return UNet(
        in_channels=config.get("in_channels", 5),
        out_channels=config.get("out_channels", 1),
        base_channels=config.get("base_channels", 64),
        dropout=config.get("dropout", 0.2),
        use_se=bool(config.get("use_se", False)),
        use_ppm=bool(config.get("use_ppm", False)),
        se_reduction=int(config.get("se_reduction", 16)),
        ppm_bins=tuple(config.get("ppm_bins", (1, 2, 3, 6))),
        deep_supervision=bool(config.get("deep_supervision", False)),
        supervision_weights=tuple(
            config.get("deep_supervision_weights", SUPERVISION_WEIGHTS)
        ),
    )


def _create_satlaspretrain_unet(config: Dict[str, Any]) -> nn.Module:
    logger.info("Creating SatlasPretrain U-Net architecture")
    try:
        from src.models.satlaspretrain_unet import SatlasPretrainUNet
    except ImportError as e:
        logger.error(f"Failed to import SatlasPretrainUNet: {e}")
        logger.error("Make sure satlaspretrain-models is installed: pip install satlaspretrain-models")
        raise

    encoder_config = config.get("encoder", {})
    encoder_name = encoder_config.get("name", "resnet50")
    valid_encoders = ["resnet50", "resnet152", "swin_v2_base", "swin_v2_tiny"]
    if encoder_name not in valid_encoders:
        raise ValueError(f"Unknown encoder name: {encoder_name}. Supported: {valid_encoders}")

    ppm_bins_raw = config.get("ppm_bins", (1, 2, 3, 6))
    ppm_bins = tuple(ppm_bins_raw) if not isinstance(ppm_bins_raw, tuple) else ppm_bins_raw

    return SatlasPretrainUNet(
        in_channels=config.get("in_channels", 5),
        out_channels=config.get("out_channels", 1),
        encoder_name=encoder_name,
        pretrained=encoder_config.get("pretrained", True),
        freeze_encoder=encoder_config.get("freeze_encoder", True),
        decoder_dropout=config.get("decoder_dropout", 0.2),
        use_se=config.get("use_se", False),
        use_ppm=config.get("use_ppm", False),
        ppm_bins=ppm_bins,
        se_reduction=config.get("se_reduction", 16),
    )


_ARCHITECTURE_BUILDERS = {
    "unet": _create_plain_unet,
    "satlaspretrain_unet": _create_satlaspretrain_unet,
    "smp_unet": _create_smp_unet,
}


def create_model(config: Dict[str, Any]) -> nn.Module:
    """
    Create a binary segmentation model from the model config.

    Raises:
        ValueError: If architecture is unknown or configuration is invalid
    """
    _reject_removed_keys(config)
    architecture = config.get("architecture", "unet").lower()
    if architecture not in _ARCHITECTURE_BUILDERS:
        raise ValueError(
            f"Unknown architecture: {architecture}. Supported: {list(SUPPORTED_ARCHITECTURES)}"
        )
    if bool(config.get("deep_supervision", False)) and architecture != "unet":
        raise ValueError(
            "deep_supervision is supported for architecture 'unet' only, "
            f"got {architecture!r}"
        )
    return _ARCHITECTURE_BUILDERS[architecture](config)
