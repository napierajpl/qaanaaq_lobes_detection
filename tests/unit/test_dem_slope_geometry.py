import numpy as np
import pytest

from src.preprocessing.dem_slope_geometry import (
    aspect_component_from_dem,
    slope_magnitude_degrees_from_dem,
)


def _params(sx: float = 1.0, sy: float = 1.0) -> dict:
    return {"_pixel_size_x": sx, "_pixel_size_y": sy}


def test_flat_dem_zero_slope_sin_cos_defaults():
    dem = np.ones((8, 8), dtype=np.float32) * 42.0
    p = _params()
    mag = slope_magnitude_degrees_from_dem(dem, p)
    assert np.allclose(mag, 0.0, atol=1e-4)
    sin_a = aspect_component_from_dem(dem, p, "sin")
    cos_a = aspect_component_from_dem(dem, p, "cos")
    assert np.allclose(sin_a, 0.0, atol=1e-5)
    assert np.allclose(cos_a, 1.0, atol=1e-5)


def test_uniform_east_facing_slope_magnitude_and_aspect():
    # z increases with column index -> downslope points west
    dem = np.array(
        [[float(j) for j in range(12)] for _ in range(12)],
        dtype=np.float32,
    )
    p = _params(1.0, 1.0)
    mag = slope_magnitude_degrees_from_dem(dem, p)
    interior = mag[2:-2, 2:-2]
    assert np.nanmax(np.abs(interior - 45.0)) < 0.05
    sin_a = aspect_component_from_dem(dem, p, "sin")
    cos_a = aspect_component_from_dem(dem, p, "cos")
    assert np.nanmax(np.abs(sin_a[2:-2, 2:-2])) < 0.05
    assert np.nanmin(cos_a[2:-2, 2:-2]) < -0.99


def test_nodata_masks_output():
    dem = np.zeros((6, 6), dtype=np.float32)
    dem[2, 2] = np.nan
    p = {**_params(), "_dem_nodata": -9999.0}
    dem[0, 0] = -9999.0
    mag = slope_magnitude_degrees_from_dem(dem, p)
    assert np.isnan(mag[2, 2])
    assert np.isnan(mag[0, 0])
    sin_a = aspect_component_from_dem(dem, p, "sin")
    assert np.isnan(sin_a[2, 2])


def test_missing_pixel_size_raises():
    dem = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(KeyError):
        slope_magnitude_degrees_from_dem(dem, {})
