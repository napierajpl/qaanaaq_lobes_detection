"""DEM-based slope magnitude (degrees) and downslope aspect as sin/cos."""

from typing import Literal, Tuple

import numpy as np


def _pixel_sizes(params: dict) -> Tuple[float, float]:
    try:
        sx = float(params["_pixel_size_x"])
        sy = float(params["_pixel_size_y"])
    except KeyError as e:
        raise KeyError(
            "compute_block expects _pixel_size_x and _pixel_size_y "
            "(injected by create_derived_layer_raster from the reference raster)."
        ) from e
    if sx <= 0 or sy <= 0:
        raise ValueError(
            f"Pixel sizes must be positive, got _pixel_size_x={sx}, _pixel_size_y={sy}"
        )
    return sx, sy


def _dem_invalid_mask(dem: np.ndarray, params: dict) -> np.ndarray:
    invalid = np.isnan(dem)
    nd = params.get("_dem_nodata")
    if nd is not None:
        invalid |= dem == float(nd)
    return invalid


def slope_magnitude_degrees_from_dem(dem: np.ndarray, params: dict) -> np.ndarray:
    sx, sy = _pixel_sizes(params)
    z = np.asarray(dem, dtype=np.float64)
    gy, gx = np.gradient(z)
    tp_dx = gx / sx
    tp_dy = gy / sy
    slope_rad = np.arctan(np.hypot(tp_dx, tp_dy))
    out = np.degrees(slope_rad).astype(np.float32)
    out[_dem_invalid_mask(z, params)] = np.nan
    return out


def aspect_sin_cos_from_dem(
    dem: np.ndarray, params: dict
) -> Tuple[np.ndarray, np.ndarray]:
    sx, sy = _pixel_sizes(params)
    z = np.asarray(dem, dtype=np.float64)
    gy, gx = np.gradient(z)
    dx_down = -(gx / sx)
    dy_down = -(gy / sy)
    mag = np.hypot(dx_down, dy_down)
    flat = mag < 1e-12
    inv_mag = np.zeros_like(mag)
    np.divide(1.0, mag, out=inv_mag, where=~flat)
    ux = dx_down * inv_mag
    uy = dy_down * inv_mag
    theta = np.arctan2(uy, ux)
    sin_a = np.sin(theta).astype(np.float32)
    cos_a = np.cos(theta).astype(np.float32)
    sin_a[flat] = 0.0
    cos_a[flat] = 1.0
    mask = _dem_invalid_mask(z, params)
    sin_a[mask] = np.nan
    cos_a[mask] = np.nan
    return sin_a, cos_a


def aspect_component_from_dem(
    dem: np.ndarray, params: dict, component: Literal["sin", "cos"]
) -> np.ndarray:
    sin_a, cos_a = aspect_sin_cos_from_dem(dem, params)
    return sin_a if component == "sin" else cos_a
