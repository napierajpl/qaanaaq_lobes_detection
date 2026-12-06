#!/usr/bin/env python3
"""Permutation importance per input channel, broken down by illumination.

For a given checkpoint + experiment config:
  1. Run a baseline validation pass (no shuffling) to establish per-illumination
     IoU.
  2. For each input channel c, wrap the model so every forward pass shuffles
     channel c across the batch, breaking its association with the target.
     Re-run validation and record per-illumination IoU.
  3. Report the IoU drop (baseline - shuffled) per (channel, illumination).
     Channels whose shuffling causes large IoU drops are important;
     near-zero drops mean the model effectively ignores them in that regime.

Use case: identify which channels carry signal for shadow vs sun tiles,
to inform decisions about which inputs to keep, drop, or augment.

The shuffle is per-batch (one random permutation per batch). With val
shuffle=False the validation order is deterministic, so per-illumination
bucketing remains correct (we shuffle the channel value, not the sample order).
"""

import argparse
import copy
import json
import logging
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml

from src.training.loss_factory import create_criterion
from src.training.setup import (
    build_model_and_training_components,
    create_training_dataloaders,
    prepare_tiles_and_splits,
)
from src.training.setup import BINARY_IOU_THRESHOLD
from src.training.trainer import validate
from src.inference.checkpoint_loader import bind_checkpoint_normalization, load_checkpoint
from src.training.training_config import resolve_training_paths, validate_in_channels
from src.utils.path_utils import get_project_root, resolve_path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


PER_ILLUM_KEYS = (
    "val_iou",
    "val_iou_sun",
    "val_iou_shadow",
    "val_iou_mixed",
    "val_iou_ambiguous",
    "val_iou_unknown",
)


# ── config / loader plumbing (mirrors eval_val_per_illumination.py) ─────


def _deep_merge(base: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_merged_config(project_root: Path, experiment_yaml: Path) -> dict:
    base_path = project_root / "configs" / "training_config.yaml"
    with open(base_path, encoding="utf-8") as f:
        base = yaml.safe_load(f)
    with open(experiment_yaml, encoding="utf-8") as f:
        overrides = yaml.safe_load(f) or {}
    for key in ("experiment_name", "mode", "run_intention", "init_weights_from", "resume_from"):
        overrides.pop(key, None)
    return _deep_merge(base, overrides)


def _build_val_loader(config, args, project_root, checkpoint, checkpoint_path):
    resolved = resolve_training_paths(config, args.mode, project_root, None)
    train_tiles, val_tiles, _, _ = prepare_tiles_and_splits(config, resolved)
    bind_checkpoint_normalization(config, resolved, checkpoint, checkpoint_path, args.recompute_normalization)
    if args.batch_size is not None:
        config["training"]["batch_size"] = int(args.batch_size)
    _, val_loader = create_training_dataloaders(train_tiles, val_tiles, resolved, config)
    return val_tiles, val_loader, resolved


def _build_model(config, in_channels, device):
    config.setdefault("model", {}).setdefault("encoder", {})["pretrained"] = False
    return build_model_and_training_components(config, in_channels, device)


# ── channel-shuffle wrapper ─────────────────────────────────────────────


class _ChannelShuffleWrapper(nn.Module):
    """Wraps a model so each forward shuffles a single input channel across
    the batch dimension, breaking its correlation with the target.
    """

    def __init__(self, model: nn.Module, channel_idx: int, seed: Optional[int] = None) -> None:
        super().__init__()
        self.model = model
        self.channel_idx = int(channel_idx)
        self._gen = torch.Generator()
        if seed is not None:
            self._gen.manual_seed(seed)
        else:
            self._gen.manual_seed(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] < 2:
            return self.model(x)
        perm = torch.randperm(x.shape[0], generator=self._gen).to(x.device)
        x_shuf = x.clone()
        x_shuf[:, self.channel_idx] = x[perm, self.channel_idx]
        return self.model(x_shuf)


# ── channel labelling ───────────────────────────────────────────────────


def _channel_labels(layer_registry) -> List[Tuple[int, str]]:
    """Return [(channel_idx, label)] for each input channel, naming RGB
    sub-channels and broadcasting layer names for multi-band layers.
    """
    labels: List[Tuple[int, str]] = []
    offset = 0
    for layer in layer_registry._enabled:
        name = layer.spec.name
        bands = layer.spec.bands
        if name == "rgb" and bands == 3:
            for sub, suffix in enumerate(("R", "G", "B")):
                labels.append((offset + sub, f"rgb.{suffix}"))
        else:
            for sub in range(bands):
                tag = name if bands == 1 else f"{name}.{sub}"
                labels.append((offset + sub, tag))
        offset += bands
    return labels


# ── runner ──────────────────────────────────────────────────────────────


def _extract_per_illum(metrics: Dict[str, float]) -> "OrderedDict[str, float]":
    out: "OrderedDict[str, float]" = OrderedDict()
    for key in PER_ILLUM_KEYS:
        out[key] = float(metrics.get(key, float("nan")))
    return out


def _format_row(label: str, baseline: Dict[str, float], shuffled: Dict[str, float]) -> str:
    cells = [f"{label:<22s}"]
    for key in PER_ILLUM_KEYS:
        b = baseline.get(key, float("nan"))
        s = shuffled.get(key, float("nan"))
        if b != b or s != s:  # NaN check
            cells.append("    n/a ")
        else:
            drop = b - s
            cells.append(f"{drop:+.4f}")
    return "  ".join(cells)


def _format_header() -> Tuple[str, str]:
    cols = [f"{'channel':<22s}"]
    for key in PER_ILLUM_KEYS:
        short = key.replace("val_iou_", "").replace("val_iou", "all")
        cols.append(f"{short:>7s}")
    line = "  ".join(cols)
    return line, "-" * len(line)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path,
        default="configs/experiments/exp_22_sun_shadow_with_flag.yaml",
    )
    p.add_argument(
        "--checkpoint", type=Path,
        default="data/models/production/best_model_exp22.pt",
    )
    p.add_argument("--mode", type=str, default="production")
    p.add_argument("--recompute-normalization", action="store_true",
        help="Rebuild normalization stats from the config train split instead of the checkpoint "
             "(for checkpoints saved before stats were stored).")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument(
        "--output-json", type=Path, default=None,
        help="Optional path to dump full results as JSON.",
    )
    p.add_argument(
        "--channels", type=str, default=None,
        help="Optional comma-separated channel indices to permute (default: all).",
    )
    p.add_argument(
        "--seed", type=int, default=0,
        help="Seed for the per-channel shuffle generator (controls reproducibility).",
    )
    return p.parse_args()


def main() -> None:
    project_root = get_project_root(Path(__file__))
    args = _parse_args()

    exp_path = resolve_path(args.config, project_root)
    ckpt_path = resolve_path(args.checkpoint, project_root)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        sys.exit(1)

    config = _load_merged_config(project_root, exp_path)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    logger.info("Config: %s", exp_path)
    logger.info("Checkpoint: %s", ckpt_path)

    in_channels = validate_in_channels(config)

    ckpt = load_checkpoint(ckpt_path, device)
    val_tiles, val_loader, resolved = _build_val_loader(config, args, project_root, ckpt, ckpt_path)

    components = _build_model(config, in_channels, device)
    model = components.model
    criterion = create_criterion(config["training"])

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    logger.info("Loaded epoch=%s metrics_at_save=%s",
                ckpt.get("epoch", "?"),
                {k: ckpt["metrics"][k] for k in ("val_loss", "val_iou", "val_mae")
                 if k in ckpt.get("metrics", {})})

    iou_threshold = BINARY_IOU_THRESHOLD

    labels = _channel_labels(resolved.layer_registry)
    if args.channels:
        wanted = {int(s.strip()) for s in args.channels.split(",")}
        labels = [(i, n) for (i, n) in labels if i in wanted]

    logger.info("Will probe %d channels:", len(labels))
    for idx, name in labels:
        logger.info("  ch %2d  %s", idx, name)

    # Baseline run (no shuffling).
    logger.info("=== baseline (no shuffle) ===")
    baseline_result = validate(
        model, val_loader, criterion, device, epoch=0,
        iou_threshold=iou_threshold,
        val_tile_list=val_tiles,
        return_best_tile=False,
        return_batch_losses=False,
    )
    baseline = _extract_per_illum(baseline_result.metrics)
    logger.info("baseline %s", dict(baseline))

    rows: "OrderedDict[str, OrderedDict[str, float]]" = OrderedDict()
    rows["baseline"] = baseline

    for idx, name in labels:
        logger.info("=== shuffling channel %d (%s) ===", idx, name)
        wrapper = _ChannelShuffleWrapper(model, channel_idx=idx, seed=args.seed)
        wrapper.eval()
        result = validate(
            wrapper, val_loader, criterion, device, epoch=0,
            iou_threshold=iou_threshold,
            val_tile_list=val_tiles,
            return_best_tile=False,
            return_batch_losses=False,
        )
        per_illum = _extract_per_illum(result.metrics)
        rows[f"ch{idx:02d}_{name}"] = per_illum
        logger.info("ch %2d %-20s shuffled %s", idx, name, dict(per_illum))

    # Print final table of IoU drops.
    print("\n=== Permutation importance: IoU drop = baseline - shuffled ===")
    header, sep = _format_header()
    print(header)
    print(sep)
    for idx, name in labels:
        key = f"ch{idx:02d}_{name}"
        print(_format_row(f"ch{idx:02d} {name}", baseline, rows[key]))
    print(sep)
    print("baseline values:")
    print("  " + "  ".join(f"{baseline[k]:.4f}" for k in PER_ILLUM_KEYS))

    if args.output_json:
        payload = {
            "checkpoint": str(ckpt_path),
            "config": str(exp_path),
            "channels": [{"index": idx, "name": name} for idx, name in labels],
            "baseline": baseline,
            "shuffled": {k: dict(v) for k, v in rows.items() if k != "baseline"},
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Wrote JSON results to %s", args.output_json)


if __name__ == "__main__":
    main()
