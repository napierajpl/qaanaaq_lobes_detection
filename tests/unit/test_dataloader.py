import random
from pathlib import Path

import pytest
import torch

from src.training.dataloader import (
    create_data_splits,
    build_extended_train_tiles,
    build_train_sampler,
    compute_illumination_sample_weights,
    get_all_tile_ids_from_dirs,
    get_background_candidates,
    load_filtered_tiles,
    save_extended_training_tiles,
    _apply_color_augmentation,
    _color_params_from_config,
    _resolve_per_illumination_config,
    _background_cache_fingerprint,
    _load_background_candidates_cache,
    _save_background_candidates_cache,
    _background_candidates_cache_path,
)


def _make_tiles(n):
    return [
        {
            "tile_id": f"tile_{i:04d}",
            "features_path": f"tile_{i:04d}.tif",
            "targets_path": f"tile_{i:04d}.tif",
        }
        for i in range(n)
    ]


# ── color augmentation (RGB only) ───────────────────────────────────


class TestColorAugmentationRgbOnly:
    def test_leaves_non_rgb_channels_unchanged(self):
        random.seed(0)
        torch.manual_seed(0)
        features = torch.rand(5, 8, 8)
        tail = features[3:].clone()
        out = _apply_color_augmentation(features)
        assert out.shape == features.shape
        assert torch.allclose(out[3:], tail)
        assert (out[0:3] >= 0).all() and (out[0:3] <= 1).all()

    def test_skips_when_fewer_than_three_channels(self):
        f = torch.rand(2, 4, 4)
        assert torch.equal(_apply_color_augmentation(f.clone()), f)

    def test_uses_explicit_rgb_range(self):
        random.seed(0)
        torch.manual_seed(0)
        features = torch.rand(5, 8, 8)
        head = features[0:1].clone()
        out = _apply_color_augmentation(features, rgb_range=(1, 4))
        assert torch.allclose(out[0:1], head)

    def test_none_rgb_range_skips_all(self):
        features = torch.rand(5, 8, 8).clone()
        out = _apply_color_augmentation(features, rgb_range=None)
        assert out.shape == features.shape


# ── RGB dropout mechanism (exp_24) ──────────────────────────────────


class TestRgbDropout:
    def test_rgb_dropout_prob_one_replaces_with_neutral_gray(self):
        random.seed(0)
        torch.manual_seed(0)
        features = torch.rand(5, 8, 8)
        tail = features[3:].clone()
        out = _apply_color_augmentation(features, rgb_dropout_prob=1.0)
        assert torch.equal(out[0:3], torch.full((3, 8, 8), 0.5))
        assert torch.allclose(out[3:], tail)

    def test_rgb_dropout_prob_zero_leaves_rgb_perturbed_only(self):
        random.seed(0)
        torch.manual_seed(0)
        features = torch.rand(5, 8, 8)
        out = _apply_color_augmentation(features, rgb_dropout_prob=0.0)
        gray = torch.full((3, 8, 8), 0.5)
        assert not torch.equal(out[0:3], gray)


# ── per-illumination override resolution ────────────────────────────


class TestPerIlluminationOverrides:
    def test_no_overrides_returns_base_config(self):
        base = {"noise_std": 0.05, "rgb_dropout_prob": 0.0}
        merged = _resolve_per_illumination_config(base, "shadow")
        assert merged is base

    def test_no_illumination_returns_base_config(self):
        base = {
            "noise_std": 0.05,
            "per_illumination_overrides": {"shadow": {"noise_std": 0.20}},
        }
        merged = _resolve_per_illumination_config(base, None)
        assert merged is base

    def test_unknown_tag_returns_base_config(self):
        base = {
            "noise_std": 0.05,
            "per_illumination_overrides": {"shadow": {"noise_std": 0.20}},
        }
        merged = _resolve_per_illumination_config(base, "sun")
        assert merged["noise_std"] == 0.05

    def test_shadow_overrides_applied(self):
        base = {
            "noise_std": 0.06,
            "rgb_dropout_prob": 0.0,
            "brightness_range": [-0.25, 0.25],
            "per_illumination_overrides": {
                "shadow": {
                    "noise_std": 0.20,
                    "rgb_dropout_prob": 0.20,
                    "brightness_range": [-0.15, 0.15],
                },
            },
        }
        merged = _resolve_per_illumination_config(base, "shadow")
        assert merged["noise_std"] == 0.20
        assert merged["rgb_dropout_prob"] == 0.20
        assert merged["brightness_range"] == [-0.15, 0.15]

    def test_overrides_do_not_mutate_base(self):
        base = {
            "noise_std": 0.06,
            "per_illumination_overrides": {"shadow": {"noise_std": 0.20}},
        }
        _ = _resolve_per_illumination_config(base, "shadow")
        assert base["noise_std"] == 0.06

    def test_color_params_from_config_picks_shadow_values(self):
        cfg = {
            "noise_std": 0.06,
            "rgb_dropout_prob": 0.0,
            "per_illumination_overrides": {
                "shadow": {"noise_std": 0.20, "rgb_dropout_prob": 0.20},
                "sun": {"noise_std": 0.06},
            },
        }
        shadow = _color_params_from_config(cfg, illumination="shadow")
        sun = _color_params_from_config(cfg, illumination="sun")
        assert shadow["noise_std"] == 0.20
        assert shadow["rgb_dropout_prob"] == 0.20
        assert sun["noise_std"] == 0.06
        assert sun["rgb_dropout_prob"] == 0.0


# ── create_data_splits ──────────────────────────────────────────────


class TestCreateDataSplits:
    def test_correct_split_ratios(self):
        tiles = _make_tiles(100)
        train, val, test = create_data_splits(tiles, 0.7, 0.15, 0.15)
        assert len(train) == 70
        assert len(val) == 15
        assert len(test) == 15

    def test_splits_sum_to_total(self):
        tiles = _make_tiles(97)
        train, val, test = create_data_splits(tiles, 0.7, 0.15, 0.15)
        assert len(train) + len(val) + len(test) == len(tiles)

    def test_no_tile_in_multiple_splits(self):
        tiles = _make_tiles(100)
        train, val, test = create_data_splits(tiles, 0.7, 0.15, 0.15)
        train_ids = {t["tile_id"] for t in train}
        val_ids = {t["tile_id"] for t in val}
        test_ids = {t["tile_id"] for t in test}
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

    def test_different_seeds_produce_different_splits(self):
        tiles = _make_tiles(100)
        train_a, _, _ = create_data_splits(tiles, 0.7, 0.15, 0.15, random_seed=1)
        train_b, _, _ = create_data_splits(tiles, 0.7, 0.15, 0.15, random_seed=2)
        ids_a = [t["tile_id"] for t in train_a]
        ids_b = [t["tile_id"] for t in train_b]
        assert ids_a != ids_b

    def test_same_seed_is_reproducible(self):
        tiles = _make_tiles(100)
        train_a, val_a, test_a = create_data_splits(tiles, 0.7, 0.15, 0.15, random_seed=42)
        train_b, val_b, test_b = create_data_splits(tiles, 0.7, 0.15, 0.15, random_seed=42)
        assert [t["tile_id"] for t in train_a] == [t["tile_id"] for t in train_b]
        assert [t["tile_id"] for t in val_a] == [t["tile_id"] for t in val_b]
        assert [t["tile_id"] for t in test_a] == [t["tile_id"] for t in test_b]

    def test_invalid_splits_raise_value_error(self):
        tiles = _make_tiles(10)
        with pytest.raises(ValueError, match="must sum to 1.0"):
            create_data_splits(tiles, 0.5, 0.3, 0.3)


# ── build_extended_train_tiles ───────────────────────────────────────


class TestBuildExtendedTrainTiles:
    def test_returns_train_tiles_when_no_background(self):
        train = _make_tiles(5)
        result = build_extended_train_tiles(train, background_candidates=[])
        assert len(result) == 5
        assert all(t["tile_id"].startswith("tile_") for t in result)

    def test_adds_background_and_augmented_entries(self):
        train = _make_tiles(5)
        bg = [
            {"tile_id": f"bg_{i:04d}", "features_path": f"bg_{i:04d}.tif", "targets_path": f"bg_{i:04d}.tif"}
            for i in range(10)
        ]
        result = build_extended_train_tiles(train, bg)
        n_add = min(len(train), len(bg))
        assert len(result) == len(train) + 2 * n_add

    def test_role_field_set_correctly(self):
        train = _make_tiles(3)
        bg = [
            {"tile_id": "bg_0000", "features_path": "bg_0000.tif", "targets_path": "bg_0000.tif"},
            {"tile_id": "bg_0001", "features_path": "bg_0001.tif", "targets_path": "bg_0001.tif"},
            {"tile_id": "bg_0002", "features_path": "bg_0002.tif", "targets_path": "bg_0002.tif"},
        ]
        result = build_extended_train_tiles(train, bg)
        roles = [t["role"] for t in result]
        assert roles.count("lobe") == 3
        assert roles.count("background") == 3
        assert roles.count("augmented_lobe") == 3

    def test_augment_flag_on_augmented_entries(self):
        train = _make_tiles(4)
        bg = [
            {"tile_id": f"bg_{i:04d}", "features_path": f"bg_{i:04d}.tif", "targets_path": f"bg_{i:04d}.tif"}
            for i in range(4)
        ]
        result = build_extended_train_tiles(train, bg)
        augmented = [t for t in result if t["role"] == "augmented_lobe"]
        assert all(t.get("augment") is True for t in augmented)
        non_augmented = [t for t in result if t["role"] != "augmented_lobe"]
        assert all(t.get("augment") is not True for t in non_augmented)


# ── get_all_tile_ids_from_dirs ───────────────────────────────────────


class TestGetAllTileIdsFromDirs:
    def test_returns_intersection(self, tmp_path):
        feat_dir = tmp_path / "features"
        tgt_dir = tmp_path / "targets"
        feat_dir.mkdir()
        tgt_dir.mkdir()
        for name in ["tile_0001.tif", "tile_0002.tif", "tile_0003.tif"]:
            (feat_dir / name).write_bytes(b"")
        for name in ["tile_0002.tif", "tile_0003.tif", "tile_0004.tif"]:
            (tgt_dir / name).write_bytes(b"")
        result = get_all_tile_ids_from_dirs(feat_dir, tgt_dir)
        assert result == {"tile_0002", "tile_0003"}

    def test_returns_empty_when_no_overlap(self, tmp_path):
        feat_dir = tmp_path / "features"
        tgt_dir = tmp_path / "targets"
        feat_dir.mkdir()
        tgt_dir.mkdir()
        (feat_dir / "tile_0001.tif").write_bytes(b"")
        (tgt_dir / "tile_0099.tif").write_bytes(b"")
        result = get_all_tile_ids_from_dirs(feat_dir, tgt_dir)
        assert result == set()


# ── save / load round-trip ───────────────────────────────────────────


class TestSaveLoadRoundTrip:
    def test_save_then_load_returns_same_tiles(self, tmp_path):
        tiles = _make_tiles(5)
        out_path = tmp_path / "extended_training_tiles.json"
        save_extended_training_tiles(out_path, tiles, config={"lr": 0.001}, stats={"n": 5})
        loaded = load_filtered_tiles(out_path)
        assert loaded == tiles


# ── weighted-illumination sampler ───────────────────────────────────


def _make_illum_tiles(counts):
    out = []
    for illum, n in counts.items():
        for i in range(n):
            base = {"tile_id": f"{illum}_{i}", "features_path": "x", "targets_path": "y"}
            if illum != "background":
                base["illumination"] = illum
            out.append(base)
    return out


class TestComputeIlluminationSampleWeights:
    def test_auto_balances_lobe_buckets(self):
        tiles = _make_illum_tiles({"sun": 100, "shadow": 50, "mixed": 10, "background": 80})
        weights, buckets = compute_illumination_sample_weights(tiles, sampler_cfg={})
        assert buckets["sun"] == pytest.approx(1.0)
        assert buckets["shadow"] == pytest.approx(2.0)
        assert buckets["mixed"] == pytest.approx(10.0)
        assert buckets["background"] == pytest.approx(1.0)
        assert len(weights) == len(tiles)

    def test_explicit_overrides_take_precedence(self):
        tiles = _make_illum_tiles({"sun": 10, "shadow": 10})
        cfg = {"illumination_weights": {"shadow": 5.0, "sun": 0.5}}
        _, buckets = compute_illumination_sample_weights(tiles, cfg)
        assert buckets["sun"] == pytest.approx(0.5)
        assert buckets["shadow"] == pytest.approx(5.0)

    def test_partial_overrides_fall_back_to_auto(self):
        tiles = _make_illum_tiles({"sun": 100, "shadow": 50})
        cfg = {"illumination_weights": {"shadow": 7.0}}
        _, buckets = compute_illumination_sample_weights(tiles, cfg)
        assert buckets["sun"] == pytest.approx(1.0)
        assert buckets["shadow"] == pytest.approx(7.0)

    def test_per_sample_weights_match_bucket_lookup(self):
        tiles = _make_illum_tiles({"sun": 3, "shadow": 2, "background": 1})
        weights, buckets = compute_illumination_sample_weights(tiles, sampler_cfg={})
        for tile, w in zip(tiles, weights):
            expected_bucket = tile.get("illumination") or "background"
            assert w == pytest.approx(buckets[expected_bucket])

    def test_zero_count_bucket_does_not_create_entry(self):
        tiles = _make_illum_tiles({"sun": 5, "shadow": 5})
        _, buckets = compute_illumination_sample_weights(tiles, sampler_cfg={})
        assert "mixed" not in buckets


class TestBuildTrainSampler:
    def test_returns_none_when_no_config(self):
        sampler, buckets = build_train_sampler(_make_illum_tiles({"sun": 5}), None)
        assert sampler is None
        assert buckets is None

    def test_returns_none_when_type_missing(self):
        sampler, buckets = build_train_sampler(_make_illum_tiles({"sun": 5}), {})
        assert sampler is None
        assert buckets is None

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError):
            build_train_sampler(_make_illum_tiles({"sun": 5}), {"type": "made_up"})

    def test_weighted_illumination_oversamples_rare_bucket(self):
        torch.manual_seed(123)
        tiles = _make_illum_tiles({"sun": 100, "shadow": 25})
        sampler, buckets = build_train_sampler(tiles, {"type": "weighted_illumination"})
        assert sampler is not None
        assert buckets["shadow"] == pytest.approx(4.0)

        drawn = list(sampler)
        assert len(drawn) == len(tiles)
        shadow_idx = {i for i, t in enumerate(tiles) if t.get("illumination") == "shadow"}
        shadow_draws = sum(1 for i in drawn if i in shadow_idx)
        # auto-balanced: expect roughly equal sun/shadow → 50% each, big tolerance
        # for sample noise on 125 draws.
        assert 35 <= shadow_draws <= 90


# ── background candidates cache ─────────────────────────────────────


class TestBackgroundCandidatesCache:
    def _write_registry(self, path: Path, tiles: dict) -> None:
        import json
        path.write_text(
            json.dumps({"metadata": {}, "tiles": tiles}),
            encoding="utf-8",
        )

    def _setup_tile_dirs(self, tmp_path, feat_ids, tgt_ids):
        feat_dir = tmp_path / "features"
        tgt_dir = tmp_path / "targets"
        feat_dir.mkdir()
        tgt_dir.mkdir()
        for tid in feat_ids:
            (feat_dir / f"tile_{tid}.tif").write_bytes(b"")
        for tid in tgt_ids:
            (tgt_dir / f"tile_{tid}.tif").write_bytes(b"")
        return feat_dir, tgt_dir

    def test_cache_hit_skips_rescan(self, tmp_path):
        feat_dir, tgt_dir = self._setup_tile_dirs(
            tmp_path, {"bg_0001", "lobe_0001"}, {"bg_0001", "lobe_0001"},
        )
        reg_path = tmp_path / "tile_registry.json"
        self._write_registry(reg_path, {
            "tile_bg_0001": {"filtering": {"is_white": False}},
            "tile_lobe_0001": {"filtering": {"is_white": False}},
        })
        valid = {"tile_lobe_0001"}
        first = get_background_candidates(
            feat_dir, tgt_dir, valid, registry_path=reg_path, show_progress=False,
        )
        cache_path = _background_candidates_cache_path(reg_path, feat_dir)
        assert cache_path.exists()
        (feat_dir / "tile_bg_0002.tif").write_bytes(b"")
        (tgt_dir / "tile_bg_0002.tif").write_bytes(b"")
        second = get_background_candidates(
            feat_dir, tgt_dir, valid, registry_path=reg_path, show_progress=False,
        )
        assert second == first
        assert len(second) == 1
        assert second[0]["tile_id"] == "tile_bg_0001"

    def test_valid_tile_set_change_invalidates_cache(self, tmp_path):
        feat_dir, tgt_dir = self._setup_tile_dirs(
            tmp_path, {"bg_0001", "lobe_0001"}, {"bg_0001", "lobe_0001"},
        )
        reg_path = tmp_path / "tile_registry.json"
        self._write_registry(reg_path, {
            "tile_bg_0001": {"filtering": {"is_white": False}},
            "tile_lobe_0001": {"filtering": {"is_white": False}},
        })
        first = get_background_candidates(
            feat_dir, tgt_dir, {"tile_lobe_0001"}, registry_path=reg_path, show_progress=False,
        )
        second = get_background_candidates(
            feat_dir, tgt_dir, set(), registry_path=reg_path, show_progress=False,
        )
        assert {c["tile_id"] for c in first} == {"tile_bg_0001"}
        assert {c["tile_id"] for c in second} == {"tile_bg_0001", "tile_lobe_0001"}

    def test_registry_mtime_invalidation(self, tmp_path):
        feat_dir, tgt_dir = self._setup_tile_dirs(tmp_path, {"bg_0001"}, {"bg_0001"})
        reg_path = tmp_path / "tile_registry.json"
        self._write_registry(reg_path, {"tile_bg_0001": {"filtering": {"is_white": False}}})
        valid: set = set()
        get_background_candidates(feat_dir, tgt_dir, valid, registry_path=reg_path, show_progress=False)
        import time
        time.sleep(0.01)
        self._write_registry(reg_path, {
            "tile_bg_0001": {"filtering": {"is_white": False}},
            "tile_bg_0002": {"filtering": {"is_white": False}},
        })
        (feat_dir / "tile_bg_0002.tif").write_bytes(b"")
        (tgt_dir / "tile_bg_0002.tif").write_bytes(b"")
        refreshed = get_background_candidates(
            feat_dir, tgt_dir, valid, registry_path=reg_path, show_progress=False,
        )
        assert {c["tile_id"] for c in refreshed} == {"tile_bg_0001", "tile_bg_0002"}

    def test_fingerprint_helpers_round_trip(self, tmp_path):
        reg_path = tmp_path / "tile_registry.json"
        reg_path.write_text("{}", encoding="utf-8")
        fp = _background_cache_fingerprint({"a", "b"}, reg_path, 0.95)
        cache_path = tmp_path / "cache.json"
        candidates = [{"tile_id": "bg_0001", "features_path": "x", "targets_path": "y"}]
        _save_background_candidates_cache(cache_path, fp, candidates)
        loaded = _load_background_candidates_cache(cache_path, fp)
        assert loaded == candidates
        assert _load_background_candidates_cache(cache_path, {**fp, "white_threshold": 0.9}) is None
