import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling

from src.data_processing.raster_resample import resample_raster_to_scale


def _write_rgb(path, data: np.ndarray, pixel_size: float = 0.2, nodata=None) -> None:
    bands, height, width = data.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width, count=bands,
        dtype=data.dtype, crs="EPSG:3413", nodata=nodata,
        transform=from_origin(1000.0, 2000.0, pixel_size, pixel_size),
    ) as dst:
        dst.write(data)


def _checkerboard_2x2(height: int, width: int) -> np.ndarray:
    pattern = np.array([[0, 100], [200, 56]], dtype=np.uint8)
    return np.tile(pattern, (height // 2, width // 2))


def test_half_scale_average_halves_size_and_averages_2x2_blocks(tmp_path):
    src = tmp_path / "in.tif"
    out = tmp_path / "out.tif"
    band = _checkerboard_2x2(8, 12)
    _write_rgb(src, np.stack([band, band, band]))

    resample_raster_to_scale(src, out, scale=0.5, resampling=Resampling.average, block_rows=3)

    with rasterio.open(out) as dst:
        assert (dst.width, dst.height, dst.count) == (6, 4, 3)
        assert dst.dtypes == ("uint8", "uint8", "uint8")
        assert dst.crs.to_epsg() == 3413
        assert dst.transform.a == pytest.approx(0.4)
        assert dst.transform.e == pytest.approx(-0.4)
        assert (dst.transform.c, dst.transform.f) == (1000.0, 2000.0)
        assert dst.nodata is None
        data = dst.read()
    assert np.all(data == 89)  # mean of 0, 100, 200, 56


def test_keeps_nodata_and_odd_sizes_round_up(tmp_path):
    src = tmp_path / "in.tif"
    out = tmp_path / "out.tif"
    _write_rgb(src, np.full((1, 5, 7), 3, dtype=np.uint8), nodata=0)

    resample_raster_to_scale(src, out, scale=0.5, resampling=Resampling.nearest)

    with rasterio.open(out) as dst:
        assert (dst.width, dst.height) == (4, 3)
        assert dst.nodata == 0


def test_rejects_non_positive_scale(tmp_path):
    with pytest.raises(ValueError):
        resample_raster_to_scale(tmp_path / "a.tif", tmp_path / "b.tif", scale=0.0)
