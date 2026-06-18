#!/usr/bin/env python3
"""
Generate the enhanced loss plot from an existing MLflow run (metrics + params).
Usage: poetry run python scripts/plot_loss_from_mlflow_run.py --run-id <uuid> [--output path]
"""

import argparse
import sys
from pathlib import Path

from src.training.visualization import plot_loss
from src.utils.mlflow_plot_utils import (
    read_metric_by_step,
    read_param,
    build_config_summary,
    build_config_extra_lines,
    early_stop_counter_from_val_loss,
)


def main():
    parser = argparse.ArgumentParser(description="Generate enhanced loss plot from MLflow run")
    parser.add_argument("--run-id", required=True, help="MLflow run UUID")
    parser.add_argument("--mlruns", type=Path, default=Path("mlruns"), help="Path to mlruns directory")
    parser.add_argument("--experiment-id", type=str, default="586083506121040615", help="Experiment ID")
    parser.add_argument("--output", type=Path, default=None, help="Output path for loss.png (default: run artifacts/plots/loss_regenerated.png)")
    parser.add_argument("--intention", type=str, default=None, help="Run intention (subtitle and info box)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    mlruns = project_root / args.mlruns if not args.mlruns.is_absolute() else args.mlruns
    run_dir = mlruns / args.experiment_id / args.run_id
    if not run_dir.is_dir():
        print(f"Run directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)

    metrics_dir = run_dir / "metrics"
    params_dir = run_dir / "params"
    train_steps = read_metric_by_step(metrics_dir / "train_loss")
    val_steps = read_metric_by_step(metrics_dir / "val_loss")
    if not train_steps or not val_steps:
        print("Missing train_loss or val_loss metrics.", file=sys.stderr)
        sys.exit(1)

    steps = [s for s, _ in train_steps]
    train_loss = [v for _, v in train_steps]
    val_loss = [v for _, v in val_steps]
    if len(train_loss) != len(val_loss):
        n = min(len(train_loss), len(val_loss))
        steps, train_loss, val_loss = steps[:n], train_loss[:n], val_loss[:n]

    patience_str = read_param(params_dir, "training.early_stopping_patience")
    early_stopping_patience = int(patience_str) if patience_str and patience_str.isdigit() else None
    min_delta_str = read_param(params_dir, "training.early_stopping_min_delta")
    min_delta = float(min_delta_str) if min_delta_str else 1e-5
    early_stop_counter = early_stop_counter_from_val_loss(val_loss, min_delta) if early_stopping_patience else None
    early_stopping_min_delta = float(min_delta_str) if min_delta_str else None

    num_train = read_param(params_dir, "num_train_tiles")
    num_val = read_param(params_dir, "num_val_tiles")
    num_train_tiles = int(num_train) if num_train and num_train.isdigit() else None
    num_val_tiles = int(num_val) if num_val and num_val.isdigit() else None
    config_summary = build_config_summary(params_dir)

    freeze_str = read_param(params_dir, "model.encoder.freeze_encoder")
    freeze_encoder = freeze_str and freeze_str.lower() in ("true", "1") if freeze_str is not None else None
    unfreeze_str = read_param(params_dir, "model.encoder.unfreeze_after_epoch")
    unfreeze_after_epoch = int(unfreeze_str) if unfreeze_str and unfreeze_str.isdigit() else None

    meta_path = run_dir / "meta.yaml"
    training_start_datetime = None
    training_duration_seconds = None
    if meta_path.exists():
        meta_text = meta_path.read_text(encoding="utf-8")
        start_ms = end_ms = None
        for line in meta_text.splitlines():
            if line.startswith("start_time:"):
                val = line.split(":", 1)[1].strip()
                start_ms = int(val) if val and val != "null" else None
            elif line.startswith("end_time:"):
                val = line.split(":", 1)[1].strip()
                end_ms = int(val) if val and val != "null" else None
        if start_ms:
            from datetime import datetime, timezone
            dt = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
            training_start_datetime = dt.strftime("%Y-%m-%d %H:%M")
        if start_ms and end_ms:
            training_duration_seconds = (end_ms - start_ms) / 1000.0

    lr_steps = read_metric_by_step(metrics_dir / "learning_rate")
    learning_rate = [v for _, v in lr_steps] if lr_steps else None
    iou_steps = read_metric_by_step(metrics_dir / "val_iou")
    val_iou = [v for _, v in iou_steps] if iou_steps else None
    config_extra_lines = build_config_extra_lines(params_dir)

    fig = plot_loss(
        steps,
        train_loss,
        val_loss,
        min_val_loss=min(val_loss) if val_loss else None,
        early_stop_counter=early_stop_counter,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        config_summary=config_summary,
        config_extra_lines=config_extra_lines,
        num_train_tiles=num_train_tiles,
        num_val_tiles=num_val_tiles,
        freeze_encoder=freeze_encoder,
        unfreeze_after_epoch=unfreeze_after_epoch,
        run_intention=args.intention,
        training_start_datetime=training_start_datetime,
        training_duration_seconds=training_duration_seconds,
        learning_rate=learning_rate,
        val_iou=val_iou,
    )

    out_path = args.output
    if out_path is None:
        artifacts = run_dir / "artifacts" / "plots"
        artifacts.mkdir(parents=True, exist_ok=True)
        out_path = artifacts / "loss_regenerated.png"
    if not out_path.is_absolute():
        out_path = project_root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
