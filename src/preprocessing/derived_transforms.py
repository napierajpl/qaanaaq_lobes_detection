"""Derived-layer transforms: config-driven raster transformations with chunked I/O.

A *derived layer* is a raster channel computed from one or more existing rasters
(e.g. slope_stripes = f(RGB, DEM)).  Each transform is a subclass of
``DerivedLayerTransform`` that implements ``compute_block``.

To add a new derived layer:
1. Subclass ``DerivedLayerTransform`` and implement ``compute_block``.
2. Register it: ``TRANSFORM_REGISTRY["my_layer"] = MyTransform()``.
3. Add config in ``data_pipeline_paths.yaml`` under ``derived_layers``.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List

import numpy as np
import rasterio
from rasterio.windows import Window

from src.preprocessing.dem_slope_geometry import (
    aspect_component_from_dem,
    slope_magnitude_degrees_from_dem,
)
from src.preprocessing.texture_hints import (
    compute_gabor_slope_stripes_channel,
    compute_slope_stripes_channel,
    compute_surface_roughness_channel,
)

logger = logging.getLogger(__name__)

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, *args, **kwargs):  # type: ignore[misc]
        return it


class DerivedLayerTransform(ABC):
    name: str
    needs_global_normalization: bool = False

    @property
    @abstractmethod
    def input_names(self) -> List[str]:
        """Ordered list of required input names (e.g. ["rgb", "dem"])."""

    @property
    @abstractmethod
    def input_band_counts(self) -> Dict[str, int]:
        """Map input name → expected number of bands."""

    def get_padding(self, params: dict) -> int:
        """Pixels of border context needed to avoid edge artifacts at block seams.

        Override in subclasses. The chunked writer reads each block with this
        much extra context on every side, computes the transform on the padded
        block, then crops back to the core region before writing.
        """
        return 0

    @abstractmethod
    def compute_block(
        self, inputs: Dict[str, np.ndarray], params: dict
    ) -> np.ndarray:
        """Compute one block. Returns (H, W) float32 array."""


class SlopeStripesTransform(DerivedLayerTransform):
    name = "slope_stripes"

    @property
    def input_names(self) -> List[str]:
        return ["rgb", "dem"]

    @property
    def input_band_counts(self) -> Dict[str, int]:
        return {"rgb": 3, "dem": 1}

    def get_padding(self, params: dict) -> int:
        method = params.get("method", "gabor")
        if method == "gabor":
            sigma = params.get("sigma", 5.0)
            return int(np.ceil(sigma * 4))
        sigma_smooth = params.get("sigma_smooth", 1.5)
        sigma_structure = params.get("sigma_structure", 2.0)
        return int(np.ceil(max(sigma_smooth, sigma_structure) * 4))

    def compute_block(
        self, inputs: Dict[str, np.ndarray], params: dict
    ) -> np.ndarray:
        rgb = inputs["rgb"]
        dem = inputs["dem"]
        method = params.get("method", "gabor")
        if method == "structure_tensor":
            return compute_slope_stripes_channel(
                rgb, dem,
                sigma_smooth=params.get("sigma_smooth", 1.5),
                sigma_structure=params.get("sigma_structure", 2.0),
                alignment_power=params.get("alignment_power", 1.0),
            )
        if method == "gabor":
            return compute_gabor_slope_stripes_channel(
                rgb, dem,
                frequency=params.get("frequency", 0.15),
                sigma=params.get("sigma", 5.0),
                n_orientations=params.get("n_orientations", 16),
                alignment_power=params.get("alignment_power", 1.0),
            )
        raise ValueError(f"Unknown slope_stripes method: {method}")


class SurfaceRoughnessTransform(DerivedLayerTransform):
    name = "surface_roughness"
    needs_global_normalization = True

    @property
    def input_names(self) -> List[str]:
        return ["rgb"]

    @property
    def input_band_counts(self) -> Dict[str, int]:
        return {"rgb": 3}

    def get_padding(self, params: dict) -> int:
        window_size = params.get("window_size", 11)
        return window_size // 2 + 1

    def compute_block(
        self, inputs: Dict[str, np.ndarray], params: dict
    ) -> np.ndarray:
        rgb = inputs["rgb"]
        return compute_surface_roughness_channel(
            rgb,
            window_size=params.get("window_size", 11),
        )


class DemSlopeMagnitudeTransform(DerivedLayerTransform):
    name = "slope_magnitude_dem"

    @property
    def input_names(self) -> List[str]:
        return ["dem"]

    @property
    def input_band_counts(self) -> Dict[str, int]:
        return {"dem": 1}

    def get_padding(self, params: dict) -> int:
        return 4

    def compute_block(
        self, inputs: Dict[str, np.ndarray], params: dict
    ) -> np.ndarray:
        dem = inputs["dem"]
        return slope_magnitude_degrees_from_dem(dem, params)


class DemAspectSinTransform(DerivedLayerTransform):
    name = "slope_aspect_sin"

    @property
    def input_names(self) -> List[str]:
        return ["dem"]

    @property
    def input_band_counts(self) -> Dict[str, int]:
        return {"dem": 1}

    def get_padding(self, params: dict) -> int:
        return 4

    def compute_block(
        self, inputs: Dict[str, np.ndarray], params: dict
    ) -> np.ndarray:
        dem = inputs["dem"]
        return aspect_component_from_dem(dem, params, "sin")


class DemAspectCosTransform(DerivedLayerTransform):
    name = "slope_aspect_cos"

    @property
    def input_names(self) -> List[str]:
        return ["dem"]

    @property
    def input_band_counts(self) -> Dict[str, int]:
        return {"dem": 1}

    def get_padding(self, params: dict) -> int:
        return 4

    def compute_block(
        self, inputs: Dict[str, np.ndarray], params: dict
    ) -> np.ndarray:
        dem = inputs["dem"]
        return aspect_component_from_dem(dem, params, "cos")


TRANSFORM_REGISTRY: Dict[str, DerivedLayerTransform] = {
    "slope_stripes": SlopeStripesTransform(),
    "surface_roughness": SurfaceRoughnessTransform(),
    "slope_magnitude_dem": DemSlopeMagnitudeTransform(),
    "slope_aspect_sin": DemAspectSinTransform(),
    "slope_aspect_cos": DemAspectCosTransform(),
}


def create_derived_layer_raster(
    transform: DerivedLayerTransform,
    input_paths: Dict[str, Path],
    output_path: Path,
    params: dict,
    block_size: int = 2048,
) -> None:
    """Chunked raster creation for any derived layer transform.

    Opens all input rasters, iterates over blocks, calls
    ``transform.compute_block``, and writes a single-band float32 output.

    Each block is read with extra *padding* pixels on every side (determined
    by ``transform.get_padding(params)``) so that spatial filters see real
    neighbour data instead of edge-padded values.  After computation the
    result is cropped back to the core region before writing, eliminating
    visible seams at block boundaries.

    When ``transform.needs_global_normalization`` is True, a second pass
    rescales the entire raster to [0, 1] using the global maximum so
    values are consistent across the whole dataset (not per-block).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    padding = transform.get_padding(params)

    sources = {
        name: rasterio.open(Path(input_paths[name]))
        for name in transform.input_names
    }

    try:
        ref_name = transform.input_names[0]
        ref = sources[ref_name]
        block_params = dict(params)
        t = ref.transform
        block_params["_pixel_size_x"] = abs(float(t.a))
        block_params["_pixel_size_y"] = abs(float(t.e))
        if ref.nodata is not None:
            block_params["_dem_nodata"] = float(ref.nodata)
        H, W = ref.height, ref.width
        for name, src in sources.items():
            if (src.height, src.width) != (H, W):
                raise ValueError(
                    f"Input size mismatch: {ref_name} is {H}x{W} but "
                    f"{name} is {src.height}x{src.width}. "
                    "Resample inputs to the same grid first."
                )

        profile = ref.profile.copy()
        profile.update(count=1, dtype=np.float32, nodata=None)

        if H <= block_size and W <= block_size:
            inputs = _read_block(sources, transform, window=None)
            out_band = transform.compute_block(inputs, block_params)
            if transform.needs_global_normalization:
                out_band = _normalize_array_01(out_band)
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(out_band.astype(np.float32), 1)
            return

        if padding > 0:
            logger.info(
                "%s: using %d px padding per block edge to avoid seam artifacts.",
                transform.name, padding,
            )

        core_windows = [
            Window(c, r, min(block_size, W - c), min(block_size, H - r))
            for r in range(0, H, block_size)
            for c in range(0, W, block_size)
        ]
        with rasterio.open(output_path, "w", **profile) as dst:
            for core_win in tqdm(core_windows, desc=f"{transform.name} blocks"):
                padded_win, crop_slices = _padded_window(core_win, H, W, padding)
                inputs = _read_block(sources, transform, padded_win)
                out_padded = transform.compute_block(inputs, block_params)
                out_core = out_padded[crop_slices]
                dst.write(out_core.astype(np.float32), 1, window=core_win)
    finally:
        for src in sources.values():
            src.close()

    if transform.needs_global_normalization and (H > block_size or W > block_size):
        _global_normalize_raster(output_path, block_size)


def _padded_window(
    core: Window, raster_h: int, raster_w: int, padding: int,
) -> tuple:
    """Expand *core* window by *padding* pixels, clamped to raster bounds.

    Returns ``(padded_window, crop_slices)`` where *crop_slices* is a
    ``(row_slice, col_slice)`` tuple that extracts the core region from
    the computed padded result.
    """
    if padding <= 0:
        return core, (slice(None), slice(None))

    col_off = int(core.col_off)
    row_off = int(core.row_off)
    width = int(core.width)
    height = int(core.height)

    pad_left = min(padding, col_off)
    pad_top = min(padding, row_off)
    pad_right = min(padding, raster_w - (col_off + width))
    pad_bottom = min(padding, raster_h - (row_off + height))

    padded = Window(
        col_off - pad_left,
        row_off - pad_top,
        width + pad_left + pad_right,
        height + pad_top + pad_bottom,
    )
    crop_rows = slice(pad_top, pad_top + height)
    crop_cols = slice(pad_left, pad_left + width)
    return padded, (crop_rows, crop_cols)


def _normalize_array_01(arr: np.ndarray) -> np.ndarray:
    v_max = float(np.max(arr))
    if v_max > 1e-12:
        arr = arr / v_max
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _global_normalize_raster(path: Path, block_size: int) -> None:
    """Two-pass global normalization: find max, then divide all values."""
    with rasterio.open(path) as src:
        H, W = src.height, src.width
        windows = [
            Window(c, r, min(block_size, W - c), min(block_size, H - r))
            for r in range(0, H, block_size)
            for c in range(0, W, block_size)
        ]
        global_max = 0.0
        for window in tqdm(windows, desc="global norm: finding max"):
            block = src.read(1, window=window)
            block_max = float(np.max(block))
            global_max = max(global_max, block_max)

    if global_max < 1e-12:
        logger.warning("Global max is near zero — skipping normalization.")
        return

    logger.info("Global max = %.6f — normalizing raster to [0, 1].", global_max)
    with rasterio.open(path, "r+") as dst:
        for window in tqdm(windows, desc="global norm: rescaling"):
            block = dst.read(1, window=window)
            block = np.clip(block / global_max, 0.0, 1.0).astype(np.float32)
            dst.write(block, 1, window=window)


def _read_block(
    sources: Dict[str, rasterio.DatasetReader],
    transform: DerivedLayerTransform,
    window,
) -> Dict[str, np.ndarray]:
    inputs: Dict[str, np.ndarray] = {}
    for name in transform.input_names:
        n_bands = transform.input_band_counts[name]
        src = sources[name]
        if n_bands == 1:
            inputs[name] = src.read(1, window=window)
        else:
            bands = list(range(1, n_bands + 1))
            inputs[name] = src.read(bands, window=window)
    return inputs
