"""Tests for surface roughness (coarseness) channel computation."""

import numpy as np
import pytest

from src.preprocessing.texture_hints import compute_surface_roughness_channel
from rasterio.windows import Window

from src.preprocessing.derived_transforms import (
    TRANSFORM_REGISTRY,
    SlopeStripesTransform,
    SurfaceRoughnessTransform,
    _normalize_array_01,
    _padded_window,
)


class TestComputeSurfaceRoughnessChannel:
    def test_output_shape_matches_input(self):
        rgb = np.random.rand(3, 64, 64).astype(np.float32)
        result = compute_surface_roughness_channel(rgb)
        assert result.shape == (64, 64)

    def test_output_is_raw_local_std(self):
        """Values are raw local_std, not normalized to [0,1] per block."""
        rgb = np.random.rand(3, 64, 64).astype(np.float32) * 255
        result = compute_surface_roughness_channel(rgb)
        assert result.min() >= 0.0
        assert result.max() > 0.0

    def test_output_dtype_float32(self):
        rgb = np.random.rand(3, 32, 32).astype(np.float32)
        result = compute_surface_roughness_channel(rgb)
        assert result.dtype == np.float32

    def test_uniform_image_produces_near_zero(self):
        rgb = np.full((3, 32, 32), 128.0, dtype=np.float32)
        result = compute_surface_roughness_channel(rgb)
        assert result.max() < 1e-6

    def test_coarse_region_has_higher_values_than_smooth_region(self):
        """Single image with a smooth half and a noisy half — roughness should be higher in the noisy half."""
        img = np.full((3, 64, 128), 100.0, dtype=np.float32)
        rng = np.random.RandomState(42)
        img[:, :, 64:] += rng.rand(3, 64, 64).astype(np.float32) * 200
        result = compute_surface_roughness_channel(img)
        smooth_mean = result[:, :64].mean()
        noisy_mean = result[:, 64:].mean()
        assert noisy_mean > smooth_mean

    def test_raw_values_are_consistent_across_blocks(self):
        """Two blocks with the same content must produce the same raw values."""
        rng = np.random.RandomState(99)
        patch = rng.rand(3, 32, 32).astype(np.float32) * 255
        result_a = compute_surface_roughness_channel(patch)
        result_b = compute_surface_roughness_channel(patch)
        np.testing.assert_array_equal(result_a, result_b)

    def test_smooth_block_not_inflated_to_one(self):
        """A uniformly smooth image should NOT have max near 1.0 (old bug: per-block normalization)."""
        rgb = np.full((3, 64, 64), 100.0, dtype=np.float32)
        rng = np.random.RandomState(42)
        rgb += rng.rand(3, 64, 64).astype(np.float32) * 2
        result = compute_surface_roughness_channel(rgb)
        assert result.max() < 0.05, f"Expected very low max for a smooth image, got {result.max()}"

    def test_checkerboard_has_nonzero_roughness(self):
        pattern = np.zeros((64, 64), dtype=np.float32)
        pattern[::2, ::2] = 255.0
        pattern[1::2, 1::2] = 255.0
        rgb = np.stack([pattern, pattern, pattern], axis=0)
        result = compute_surface_roughness_channel(rgb)
        assert result.mean() > 0.0

    def test_custom_window_size(self):
        rgb = np.random.rand(3, 64, 64).astype(np.float32) * 255
        result_small = compute_surface_roughness_channel(rgb, window_size=5)
        result_large = compute_surface_roughness_channel(rgb, window_size=21)
        assert result_small.shape == result_large.shape == (64, 64)

    def test_uint8_input_handled(self):
        rgb = (np.random.rand(3, 32, 32) * 255).astype(np.uint8)
        result = compute_surface_roughness_channel(rgb)
        assert result.shape == (32, 32)
        assert result.dtype == np.float32


class TestNormalizeArray01:
    def test_normalizes_to_unit_range(self):
        arr = np.array([0.0, 0.1, 0.2, 0.5], dtype=np.float32)
        result = _normalize_array_01(arr)
        assert abs(result.max() - 1.0) < 1e-6
        assert result.min() >= 0.0

    def test_uniform_zero_stays_zero(self):
        arr = np.zeros((4, 4), dtype=np.float32)
        result = _normalize_array_01(arr)
        assert result.max() == 0.0


class TestSurfaceRoughnessTransform:
    def test_registered_in_transform_registry(self):
        assert "surface_roughness" in TRANSFORM_REGISTRY
        assert isinstance(TRANSFORM_REGISTRY["surface_roughness"], SurfaceRoughnessTransform)

    def test_needs_global_normalization(self):
        t = SurfaceRoughnessTransform()
        assert t.needs_global_normalization is True

    def test_input_names(self):
        t = SurfaceRoughnessTransform()
        assert t.input_names == ["rgb"]

    def test_input_band_counts(self):
        t = SurfaceRoughnessTransform()
        assert t.input_band_counts == {"rgb": 3}

    def test_compute_block_returns_raw_values(self):
        t = SurfaceRoughnessTransform()
        rgb = np.random.rand(3, 32, 32).astype(np.float32) * 255
        result = t.compute_block({"rgb": rgb}, {"window_size": 7})
        assert result.shape == (32, 32)
        assert result.dtype == np.float32
        assert result.min() >= 0.0

    def test_compute_block_default_params(self):
        t = SurfaceRoughnessTransform()
        rgb = np.random.rand(3, 32, 32).astype(np.float32) * 255
        result = t.compute_block({"rgb": rgb}, {})
        assert result.shape == (32, 32)

    def test_get_padding_default(self):
        t = SurfaceRoughnessTransform()
        assert t.get_padding({}) == 11 // 2 + 1  # 6

    def test_get_padding_custom_window(self):
        t = SurfaceRoughnessTransform()
        assert t.get_padding({"window_size": 21}) == 21 // 2 + 1  # 11


class TestSlopeStripesTransformPadding:
    def test_gabor_padding(self):
        t = SlopeStripesTransform()
        pad = t.get_padding({"method": "gabor", "sigma": 5.0})
        assert pad == 20

    def test_structure_tensor_padding(self):
        t = SlopeStripesTransform()
        pad = t.get_padding({"method": "structure_tensor", "sigma_structure": 2.0})
        assert pad == 8


class TestPaddedWindow:
    def test_no_padding_returns_original(self):
        core = Window(100, 200, 512, 512)
        padded, slices = _padded_window(core, 10000, 10000, 0)
        assert padded == core
        assert slices == (slice(None), slice(None))

    def test_interior_block_fully_padded(self):
        core = Window(1000, 2000, 512, 512)
        padded, (rs, cs) = _padded_window(core, 10000, 10000, 20)
        assert padded.col_off == 980
        assert padded.row_off == 1980
        assert padded.width == 552
        assert padded.height == 552
        assert rs == slice(20, 532)
        assert cs == slice(20, 532)

    def test_top_left_corner_clamped(self):
        core = Window(0, 0, 512, 512)
        padded, (rs, cs) = _padded_window(core, 10000, 10000, 20)
        assert padded.col_off == 0
        assert padded.row_off == 0
        assert padded.width == 532
        assert padded.height == 532
        assert rs == slice(0, 512)
        assert cs == slice(0, 512)

    def test_bottom_right_corner_clamped(self):
        core = Window(9600, 9600, 400, 400)
        padded, (rs, cs) = _padded_window(core, 10000, 10000, 20)
        assert padded.col_off == 9580
        assert padded.row_off == 9580
        assert padded.width == 420
        assert padded.height == 420
        assert rs == slice(20, 420)
        assert cs == slice(20, 420)

    def test_crop_produces_correct_shape(self):
        core = Window(500, 500, 2048, 2048)
        padded, (rs, cs) = _padded_window(core, 8000, 8000, 6)
        fake = np.zeros((padded.height, padded.width))
        cropped = fake[rs, cs]
        assert cropped.shape == (2048, 2048)
