"""Helpers for reading MLflow run metrics/params and building loss-plot inputs."""

import ast
from pathlib import Path
from typing import Optional, Sequence


def read_metric_by_step(metric_path: Path) -> list[tuple[int, float]]:
    out = []
    with open(metric_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                step = int(parts[2])
                value = float(parts[1])
                out.append((step, value))
    out.sort(key=lambda x: x[0])
    return out


def read_param(params_dir: Path, key: str) -> Optional[str]:
    path = params_dir / key
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").strip()


def format_param_display(val: Optional[str]) -> str:
    if val is None:
        return "?"
    try:
        f = float(val)
        s = f"{f:.10f}".rstrip("0").rstrip(".")
        return s if s else "0"
    except (ValueError, TypeError):
        return val


def build_config_summary(params_dir: Path) -> str:
    keys = [
        "model.architecture", "model.dropout", "model.encoder.name", "model.encoder.pretrained",
        "model.encoder.freeze_encoder", "model.encoder.unfreeze_after_epoch", "model.decoder_dropout",
        "model.output_activation", "training.batch_size", "training.num_epochs", "training.learning_rate",
        "training.loss_function", "data.tile_size", "data.train_split",
    ]
    numeric_keys = {"dropout", "decoder_dropout", "batch_size", "num_epochs", "learning_rate", "tile_size", "train_split"}
    parts = []
    for k in keys:
        v = read_param(params_dir, k)
        short = k.split(".")[-1] if "." in k else k
        if short in numeric_keys and v is not None:
            v = format_param_display(v)
        parts.append(f"{short}={v}" if v is not None else f"{short}=?")
    return " | ".join(parts)


_RGB_BAND_NAMES = ("red", "green", "blue")


def parse_band_indices(raw: Optional[str]) -> Optional[tuple[int, ...]]:
    if raw is None or raw.strip() in ("", "None"):
        return None
    value = ast.literal_eval(raw)
    if not isinstance(value, (list, tuple)):
        return None
    return tuple(int(item) for item in value)


def rgb_channel_label(
    band_indices: Optional[Sequence[int]],
    bands: Optional[int] = None,
) -> str:
    if not band_indices:
        if bands in (None, 3):
            return "rgb"
        if bands == 1:
            return "rgb (1 band)"
        return f"rgb ({bands} bands)"
    names = [
        _RGB_BAND_NAMES[index] if 0 <= index < len(_RGB_BAND_NAMES) else f"band {index}"
        for index in band_indices
    ]
    if names == ["red", "green", "blue"]:
        return "rgb"
    return ", ".join(names)


def _enabled_channel_label(params_dir: Path, name: str) -> str:
    if name != "rgb":
        return name
    raw_bands = read_param(params_dir, "layers.rgb.bands")
    bands = int(raw_bands) if raw_bands and raw_bands.isdigit() else None
    return rgb_channel_label(
        parse_band_indices(read_param(params_dir, "layers.rgb.band_indices")),
        bands,
    )


def build_config_extra_lines(params_dir: Path) -> list[str]:
    import re
    enabled_files = sorted(params_dir.glob("layers.*.enabled"))
    channels: list[str] = []
    for f in enabled_files:
        val = f.read_text(encoding="utf-8").strip().lower()
        if val in ("true", "1"):
            m = re.match(r"layers\.(.+)\.enabled", f.name)
            if m:
                channels.append(_enabled_channel_label(params_dir, m.group(1)))
    lines = ["channels:"]
    lines.extend(f"  + {ch}" for ch in channels)

    aug = read_param(params_dir, "data.augmentation")
    aug_on = aug and aug.strip().lower() in ("true", "1")
    lines.append(f"augmentation: {'on' if aug_on else 'off'}")

    bg_ratio_str = read_param(params_dir, "data.background_ratio")
    bg_ratio = float(bg_ratio_str) if bg_ratio_str else 0.0
    if bg_ratio > 0:
        lines.append(f"background: {bg_ratio:.0%} of train set")
    else:
        lines.append("background: off")
    return lines


def early_stop_counter_from_val_loss(val_loss: list[float], min_delta: float = 1e-5) -> list[int]:
    counter = []
    best = float("inf")
    for v in val_loss:
        if v < best - min_delta:
            best = v
            counter.append(0)
        else:
            counter.append(counter[-1] + 1 if counter else 1)
    return counter
