"""Resample a raster to a coarser or finer ground sampling distance by a scale factor."""

import math
from pathlib import Path

import rasterio
from rasterio import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from rasterio.windows import Window


def scaled_grid(src: rasterio.DatasetReader, scale: float) -> tuple[Affine, int, int]:
    transform = src.transform * Affine.scale(1.0 / scale)
    width = math.ceil(src.width * scale)
    height = math.ceil(src.height * scale)
    return transform, width, height


def _row_windows(height: int, width: int, block_rows: int):
    for row in range(0, height, block_rows):
        yield Window(0, row, width, min(block_rows, height - row))


def resample_raster_to_scale(
    input_path: Path,
    output_path: Path,
    scale: float,
    resampling: Resampling = Resampling.average,
    block_rows: int = 1024,
) -> Path:
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        transform, width, height = scaled_grid(src, scale)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff", transform=transform, width=width, height=height,
            compress="lzw", tiled=True, blockxsize=512, blockysize=512,
        )
        vrt_kwargs = dict(
            crs=src.crs, transform=transform, width=width, height=height,
            resampling=resampling,
        )
        with WarpedVRT(src, **vrt_kwargs) as vrt, rasterio.open(output_path, "w", **profile) as dst:
            for window in _row_windows(height, width, block_rows):
                dst.write(vrt.read(window=window), window=window)
    return output_path
