"""Training setup: tile loading/splits, dataloaders, model and training components."""

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim

from src.models.factory import create_model
from src.training.dataloader import (
    load_filtered_tiles,
    load_extended_training_tiles,
    create_data_splits,
    create_dataloaders,
    get_background_candidates,
)
from src.training.layer_registry import LayerRegistry
from src.training.loss_factory import create_criterion
from src.training.spatial_split import (
    SpatialSplitConfig,
    create_spatial_splits,
    load_pixel_bounds,
)
from src.training.training_config import (
    ResolvedTrainingPaths,
    validate_data_splits,
    apply_illumination_filter,
)
from src.training.visualization import (
    get_representative_tile_ids_for_viz,
    resolve_representative_tiles,
)

logger = logging.getLogger(__name__)


def _add_background_tiles(
    train_tiles: List[dict],
    all_filtered_tiles: List[dict],
    resolved: "ResolvedTrainingPaths",
    background_ratio: float,
) -> List[dict]:
    rgb_dir = resolved.layer_registry.get_layer_dir("rgb")
    if rgb_dir is None:
        logger.warning("Cannot add background tiles: rgb layer dir not found")
        return train_tiles

    filtered_ids = {t["tile_id"] for t in all_filtered_tiles}
    candidates = get_background_candidates(
        rgb_dir, resolved.targets_dir, filtered_ids,
        white_threshold=0.95, show_progress=True,
    )
    if not candidates:
        logger.warning("No background candidates found")
        return train_tiles

    n_lobe = len(train_tiles)
    n_target = int(round(n_lobe * background_ratio / (1.0 - background_ratio)))
    n_bg = min(n_target, len(candidates))

    import random as _rng
    bg_sample = _rng.Random(42).sample(candidates, n_bg)
    for t in bg_sample:
        t["role"] = "background"
    for t in train_tiles:
        t.setdefault("role", "lobe")

    logger.info(
        "Background tiles: added %d/%d candidates (%.0f%% of total training set = %d)",
        n_bg, len(candidates),
        100.0 * n_bg / (n_lobe + n_bg), n_lobe + n_bg,
    )
    return train_tiles + bg_sample


@dataclass
class TrainingComponents:
    model: torch.nn.Module
    criterion: torch.nn.Module
    optimizer: torch.optim.Optimizer
    lr_scheduler: Optional[Any]
    iou_threshold: float
    early_stopping_patience: Optional[int]
    early_stopping_min_delta: float
    max_grad_norm: Optional[float]
    num_params: int
    trainable_params: int
    architecture: str


def _random_splits(tiles: List[dict], data_config: dict) -> Tuple[List[dict], List[dict], List[dict], dict]:
    train, val, test = create_data_splits(
        tiles,
        train_split=data_config["train_split"],
        val_split=data_config["val_split"],
        test_split=data_config["test_split"],
    )
    report = {"strategy": "random", "sizes": {"train": len(train), "val": len(val), "test": len(test)}}
    return train, val, test, report


def _spatial_splits(
    tiles: List[dict], data_config: dict, registry_path: Path,
) -> Tuple[List[dict], List[dict], List[dict], dict]:
    options = dict(data_config.get("spatial_split") or {})
    split_config = SpatialSplitConfig(
        train_fraction=data_config["train_split"],
        val_fraction=data_config["val_split"],
        test_fraction=data_config["test_split"],
        **options,
    )
    bounds, stride = load_pixel_bounds(registry_path)
    return create_spatial_splits(tiles, bounds, stride, split_config)


_SPLIT_STRATEGIES = {"random": _random_splits, "spatial_blocks": _spatial_splits}


def split_tiles(
    tiles: List[dict], data_config: dict, registry_path: Path,
) -> Tuple[List[dict], List[dict], List[dict], dict]:
    strategy = data_config.get("split_strategy", "random")
    if strategy not in _SPLIT_STRATEGIES:
        raise ValueError(
            f"Unknown data.split_strategy '{strategy}'. Choose one of {sorted(_SPLIT_STRATEGIES)}."
        )
    validate_data_splits(data_config["train_split"], data_config["val_split"], data_config["test_split"])
    if strategy == "random":
        return _random_splits(tiles, data_config)
    return _spatial_splits(tiles, data_config, registry_path)


def prepare_tiles_and_splits(
    config: dict,
    resolved: ResolvedTrainingPaths,
    max_tiles: Optional[int] = None,
) -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    all_tiles = load_filtered_tiles(resolved.filtered_tiles_path)
    if max_tiles is not None:
        viz_config = config.get("visualization", {})
        rep_tile_ids = get_representative_tile_ids_for_viz(
            viz_config, resolved.path_key, resolved.tile_size
        )
        rep_tiles = resolve_representative_tiles(all_tiles, rep_tile_ids) if rep_tile_ids else []
        rep_ids_set = {t.get("tile_id") for t in rep_tiles if t.get("tile_id")}
        remaining = [t for t in all_tiles if t.get("tile_id") not in rep_ids_set]
        n_rep = len(rep_tiles)
        n_remaining = max(0, max_tiles - n_rep)
        rng = np.random.default_rng(42)
        if n_remaining > 0 and remaining:
            n_take = min(n_remaining, len(remaining))
            indices = rng.choice(len(remaining), size=n_take, replace=False)
            sampled = [remaining[i] for i in indices]
            all_tiles = rep_tiles + sampled
        else:
            all_tiles = rep_tiles if rep_tiles else all_tiles[:max_tiles]
        logger.info(
            f"Capped to {max_tiles} tiles (included {n_rep} representative, "
            f"+ {len(all_tiles) - n_rep} random; total: {len(all_tiles)})"
        )
    else:
        logger.info(f"Total tiles: {len(all_tiles)}")

    registry_path = resolved.filtered_tiles_path.parent / "tile_registry.json"
    train_tiles, val_tiles, test_tiles, split_report = split_tiles(
        all_tiles, config["data"], registry_path,
    )
    logger.info(f"Train: {len(train_tiles)}, Val: {len(val_tiles)}, Test: {len(test_tiles)}")
    logger.info("Split report: %s", split_report)

    use_bg_aug = config["data"].get("use_background_and_augmentation", False)
    extended_path = resolved.filtered_tiles_path.parent / "extended_training_tiles.json"
    if use_bg_aug and extended_path.exists():
        train_tiles, ext_config, ext_stats = load_extended_training_tiles(extended_path)
        logger.info(
            f"Loaded extended training set from {extended_path}: {len(train_tiles)} tiles "
            f"(stats: {ext_stats})"
        )
    elif use_bg_aug:
        logger.warning(
            "use_background_and_augmentation is true but extended_training_tiles.json not found at %s; "
            "using filtered_tiles split only. For background + augmentation run prepare_extended_training_set.py.",
            extended_path,
        )

    illumination_filter = config["data"].get("illumination_filter") or "all"
    illumination_include_background = config["data"].get("illumination_include_background", False)
    before_train, before_val, before_test = len(train_tiles), len(val_tiles), len(test_tiles)
    train_tiles, val_tiles, test_tiles = apply_illumination_filter(
        train_tiles, val_tiles, test_tiles,
        illumination_filter, illumination_include_background,
    )
    if illumination_filter in ("shadow", "sun"):
        logger.info(
            f"Illumination filter '{illumination_filter}': train {before_train}->{len(train_tiles)}, "
            f"val {before_val}->{len(val_tiles)}, test {before_test}->{len(test_tiles)}"
            + (" (background included)" if illumination_include_background else " (no background)")
        )

    background_ratio = float(config["data"].get("background_ratio", 0.0))
    if background_ratio > 0:
        train_tiles = _add_background_tiles(
            train_tiles, all_tiles, resolved, background_ratio,
        )

    return train_tiles, val_tiles, test_tiles, all_tiles


def create_training_dataloaders(
    train_tiles: List[dict],
    val_tiles: List[dict],
    resolved: ResolvedTrainingPaths,
    config: dict,
):
    train_augmentation = config["data"].get("augmentation", False)
    augmentation_config = config["data"].get("augmentation_config", {})
    sampler_config = config["data"].get("sampler") or None
    num_workers = int(config["data"].get("dataloader_num_workers", 0))
    logger.info(
        "DataLoader num_workers=%d%s",
        num_workers,
        " (parallel load+augment)" if num_workers > 0 else " (main thread; default on Windows)",
    )
    if sampler_config:
        from src.training.dataloader import compute_illumination_sample_weights
        _, bucket_weights = compute_illumination_sample_weights(train_tiles, sampler_config)
        logger.info(
            "Train sampler: type=%s  bucket_weights=%s",
            sampler_config.get("type"),
            {k: round(v, 3) for k, v in sorted(bucket_weights.items())},
        )
    if sys.platform == "win32" and num_workers > 0:
        logger.warning(
            "dataloader_num_workers=%d on Windows often makes the first batches very slow (spawn + GeoTIFF I/O). "
            "If epochs are much slower than before, set data.dataloader_num_workers: 0 in config.",
            num_workers,
        )
    return create_dataloaders(
        train_tiles,
        val_tiles,
        resolved.targets_dir,
        resolved.layer_registry,
        batch_size=config["training"]["batch_size"],
        num_workers=num_workers,
        tile_size=resolved.tile_size,
        target_mode=resolved.target_mode,
        binary_threshold=resolved.binary_threshold,
        train_augmentation=train_augmentation,
        augmentation_config=augmentation_config,
        sampler_config=sampler_config,
    )


def build_model_and_training_components(
    config: dict,
    in_channels: int,
    target_mode: str,
    device: torch.device,
) -> TrainingComponents:
    logger.info("Creating model...")
    model_config = dict(config["model"])
    model_config["in_channels"] = in_channels
    if target_mode == "binary":
        model_config["proximity_max"] = 1
        model_config["output_activation"] = "sigmoid"
    model = create_model(model_config).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,} (trainable: {trainable_params:,})")

    architecture = config["model"].get("architecture", "unet")
    logger.info(f"Architecture: {architecture}")
    if architecture in ("satlaspretrain_unet", "smp_unet"):
        enc_cfg = config["model"].get("encoder", {})
        logger.info(
            f"Encoder: {enc_cfg.get('name', 'unknown')} "
            f"(pretrained={enc_cfg.get('pretrained', False)}, "
            f"frozen={enc_cfg.get('freeze_encoder', False)})"
        )

    iou_threshold = (
        0.5 if target_mode == "binary"
        else config["training"].get("iou_threshold", 5.0)
    )
    criterion = create_criterion(config["training"], target_mode=target_mode)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    lr_scheduler = None
    lr_scheduler_config = config["training"].get("lr_scheduler")
    if lr_scheduler_config and str(lr_scheduler_config).lower() != "none":
        if lr_scheduler_config == "ReduceLROnPlateau":
            lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=config["training"].get("lr_scheduler_factor", 0.5),
                patience=config["training"].get("lr_scheduler_patience", 10),
                min_lr=config["training"].get("lr_scheduler_min_lr", 1e-6),
            )
            patience = config["training"].get("lr_scheduler_patience", 10)
            factor = config["training"].get("lr_scheduler_factor", 0.5)
            logger.info(f"Using ReduceLROnPlateau scheduler (patience={patience}, factor={factor})")
        else:
            logger.warning(f"Unknown LR scheduler '{lr_scheduler_config}', ignoring")
    else:
        logger.info("No LR scheduler (fixed learning rate)")

    early_stopping_patience = config["training"].get("early_stopping_patience")
    early_stopping_min_delta = config["training"].get("early_stopping_min_delta", 0.0)
    if early_stopping_patience:
        escore = config["training"].get("early_stopping_score", "val_loss")
        if escore == "composite":
            wl = config["training"].get("early_stopping_composite_loss_weight", 1.0)
            wi = config["training"].get("early_stopping_composite_iou_weight", 1.0)
            logger.info(
                "Early stopping enabled (patience=%s, min_delta=%s, score=composite: %s*loss - %s*iou)",
                early_stopping_patience, early_stopping_min_delta, wl, wi,
            )
        else:
            logger.info(
                f"Early stopping enabled (patience={early_stopping_patience}, "
                f"min_delta={early_stopping_min_delta}, score=val_loss)",
            )

    max_grad_norm = config["training"].get("max_grad_norm")
    if max_grad_norm:
        logger.info(f"Gradient clipping enabled (max_norm={max_grad_norm})")

    return TrainingComponents(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        iou_threshold=iou_threshold,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        max_grad_norm=max_grad_norm,
        num_params=num_params,
        trainable_params=trainable_params,
        architecture=architecture,
    )
