from satlaspretrain_models.utils import SatlasPretrain_weights

from src.models.satlaspretrain_unet import SatlasPretrainUNet


def test_swin_identifiers_are_sentinel2_rgb_weights():
    ids = SatlasPretrainUNet._MODEL_IDENTIFIERS
    assert ids["swin_v2_tiny"] == "Sentinel2_SwinT_SI_RGB"
    assert ids["swin_v2_base"] == "Sentinel2_SwinB_SI_RGB"
    assert ids["swin_v2_tiny"] in SatlasPretrain_weights
    assert ids["swin_v2_base"] in SatlasPretrain_weights
