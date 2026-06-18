"""Predict all tiles in a region and stitch into a single georeferenced GeoTIFF."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from rasterio.windows import Window

from src.training.layer_registry import LayerRegistry

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

logger = logging.getLogger(__name__)

NODATA = -1.0


class MosaicPredictor:
    def __init__(
        self,
        model: torch.nn.Module,
        layer_registry: LayerRegistry,
        tile_size: int,
        device: torch.device,
    ):
        self._model = model
        self._layer_registry = layer_registry
        self._tile_size = tile_size
        self._device = device
        self._model.eval()

    def predict_tile(self, tile_id: str, tile_info: Optional[Dict] = None) -> np.ndarray:
        features = self._layer_registry.load_tile(tile_id, self._tile_size, tile_info=tile_info)
        tensor = torch.from_numpy(features).float().unsqueeze(0).to(self._device)
        with torch.no_grad():
            pred = self._model(tensor)
        return pred.squeeze(0).squeeze(0).cpu().numpy()

    def predict_boundary_mosaic(
        self,
        tile_entries: List[Dict],
        source_raster_path: Path,
        output_path: Path,
        batch_size: int = 1,
    ) -> Path:
        bbox = _compute_pixel_bbox(tile_entries)
        height = bbox["row_max"] - bbox["row_min"]
        width = bbox["col_max"] - bbox["col_min"]
        logger.info(
            "Mosaic bbox: rows [%d, %d), cols [%d, %d) -> %d x %d px",
            bbox["row_min"], bbox["row_max"],
            bbox["col_min"], bbox["col_max"],
            height, width,
        )

        logger.info("Allocating output arrays (%.1f MB)...",
                     (height * width * 5) / (1024 * 1024))
        accumulator = np.zeros((height, width), dtype=np.float32)
        weight = np.zeros((height, width), dtype=np.uint8)

        bounds_lookup = {e["tile_id"]: e["pixel_bounds"] for e in tile_entries}

        pbar = tqdm(tile_entries, desc="Predicting tiles", unit="tile")
        for i, entry in enumerate(pbar):
            tid = entry["tile_id"]
            if batch_size <= 1:
                pred = self.predict_tile(tid, tile_info=entry)
            else:
                pred = self._predict_batch_single(entry, batch_size, tile_entries, i, bounds_lookup, bbox, accumulator, weight)
                continue

            pb = bounds_lookup[tid]
            r0 = pb["row_start"] - bbox["row_min"]
            c0 = pb["col_start"] - bbox["col_min"]
            accumulator[r0 : r0 + pred.shape[0], c0 : c0 + pred.shape[1]] += pred
            weight[r0 : r0 + pred.shape[0], c0 : c0 + pred.shape[1]] += 1

        mask = weight > 0
        result = np.full((height, width), NODATA, dtype=np.float32)
        result[mask] = accumulator[mask] / weight[mask]

        crs, src_transform = _read_source_geo(source_raster_path)
        mosaic_transform = _offset_transform(src_transform, bbox["row_min"], bbox["col_min"])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            output_path, "w", driver="GTiff",
            height=height, width=width, count=1,
            dtype="float32", crs=crs, transform=mosaic_transform,
            nodata=NODATA, compress="lzw",
        ) as dst:
            dst.write(result, 1)

        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info("Wrote mosaic to %s (%.1f MB)", output_path, size_mb)
        return output_path

    def _predict_batch_single(self, entry, batch_size, tile_entries, current_idx,
                              bounds_lookup, bbox, accumulator, weight):
        """Fallback: batch_size>1 still processes one-at-a-time for simplicity."""
        tid = entry["tile_id"]
        pred = self.predict_tile(tid, tile_info=entry)
        pb = bounds_lookup[tid]
        r0 = pb["row_start"] - bbox["row_min"]
        c0 = pb["col_start"] - bbox["col_min"]
        accumulator[r0 : r0 + pred.shape[0], c0 : c0 + pred.shape[1]] += pred
        weight[r0 : r0 + pred.shape[0], c0 : c0 + pred.shape[1]] += 1
        return pred


def _compute_pixel_bbox(tile_entries: List[Dict]) -> Dict[str, int]:
    row_min = min(e["pixel_bounds"]["row_start"] for e in tile_entries)
    row_max = max(e["pixel_bounds"]["row_end"] for e in tile_entries)
    col_min = min(e["pixel_bounds"]["col_start"] for e in tile_entries)
    col_max = max(e["pixel_bounds"]["col_end"] for e in tile_entries)
    return {
        "row_min": row_min, "row_max": row_max,
        "col_min": col_min, "col_max": col_max,
    }


def _read_source_geo(source_raster_path: Path) -> Tuple[rasterio.crs.CRS, Affine]:
    with rasterio.open(source_raster_path) as src:
        return src.crs, src.transform


def _offset_transform(src_transform: Affine, row_offset: int, col_offset: int) -> Affine:
    window = Window(col_off=col_offset, row_off=row_offset, width=1, height=1)
    return rasterio.windows.transform(window, src_transform)
