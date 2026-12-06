from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from torch import nn

from src.inference import checkpoint_loader
from src.inference.checkpoint_loader import bind_checkpoint_normalization
from src.training.layer_registry import LayerRegistry, ResolvedLayer, LayerSpec
from src.training.trainer import save_training_checkpoint


def _standardized_registry(tmp_path: Path) -> LayerRegistry:
    spec = LayerSpec(name="dem", bands=1, normalization="standardize", enabled=True, source="raster")
    return LayerRegistry([ResolvedLayer(spec=spec, tile_dir=tmp_path)])


def _rgb_only_registry(tmp_path: Path) -> LayerRegistry:
    spec = LayerSpec(name="rgb", bands=3, normalization="rgb", enabled=True, source="raster")
    return LayerRegistry([ResolvedLayer(spec=spec, tile_dir=tmp_path)])


class _Resolved:
    def __init__(self, registry: LayerRegistry):
        self.layer_registry = registry


STATS = {"dem": {"mean": 10.0, "std": 2.0}}


def test_binds_stats_stored_in_checkpoint(tmp_path):
    registry = _standardized_registry(tmp_path)
    bind_checkpoint_normalization(
        {}, _Resolved(registry), {"normalization_stats": STATS}, tmp_path / "best.pt", recompute=False,
    )
    assert registry.normalization_stats == STATS


def test_missing_stats_in_checkpoint_fail_with_recompute_hint(tmp_path):
    registry = _standardized_registry(tmp_path)
    with pytest.raises(ValueError, match="--recompute-normalization"):
        bind_checkpoint_normalization({}, _Resolved(registry), {}, tmp_path / "old.pt", recompute=False)


def test_rgb_only_model_needs_no_stats(tmp_path):
    registry = _rgb_only_registry(tmp_path)
    stats = bind_checkpoint_normalization({}, _Resolved(registry), {}, tmp_path / "old.pt", recompute=False)
    assert stats == {}


def test_recompute_uses_fitted_stats_instead_of_checkpoint(tmp_path, monkeypatch):
    registry = _standardized_registry(tmp_path)
    fitted = {"dem": {"mean": 1.0, "std": 3.0}}
    monkeypatch.setattr(checkpoint_loader, "_fit_stats_from_train_split", lambda config, resolved: fitted)
    bind_checkpoint_normalization(
        {}, _Resolved(registry), {"normalization_stats": STATS}, tmp_path / "x.pt", recompute=True,
    )
    assert registry.normalization_stats == fitted


def test_checkpoints_with_different_stats_cannot_share_a_registry(tmp_path):
    registry = _standardized_registry(tmp_path)
    bind_checkpoint_normalization({}, _Resolved(registry), {"normalization_stats": STATS}, tmp_path / "a.pt", False)
    other = {"dem": {"mean": 99.0, "std": 2.0}}
    with pytest.raises(ValueError, match="different normalization stats"):
        bind_checkpoint_normalization({}, _Resolved(registry), {"normalization_stats": other}, tmp_path / "b.pt", False)


def test_saved_checkpoint_carries_normalization_stats(tmp_path):
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "best.pt"
    save_training_checkpoint(
        path, model, optimizer, epoch=3, metrics={"val_iou": 0.5},
        checkpoint_metadata={"normalization_stats": STATS, "layer_names": ["dem"]},
    )
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["normalization_stats"] == STATS
    assert saved["layer_names"] == ["dem"]


def test_standardize_layer_without_stats_raises(tmp_path):
    layer_dir = tmp_path / "dem"
    layer_dir.mkdir()
    data = np.full((1, 4, 4), 5.0, dtype=np.float32)
    with rasterio.open(
        layer_dir / "tile_0000.tif", "w", driver="GTiff", height=4, width=4, count=1,
        dtype="float32", transform=from_origin(0, 4, 1, 1),
    ) as dst:
        dst.write(data)
    spec = LayerSpec(name="dem", bands=1, normalization="standardize", enabled=True, source="raster")
    registry = LayerRegistry([ResolvedLayer(spec=spec, tile_dir=layer_dir)])
    with pytest.raises(ValueError, match="No normalization stats"):
        registry.load_tile("tile_0000", 4)
