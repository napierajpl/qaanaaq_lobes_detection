"""
MLflow run setup: run start message, config/trial logging, initial loss placeholder, loss plot options.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import mlflow

from src.utils.mlflow_plot_utils import rgb_channel_label
from src.utils.mlflow_utils import log_training_config, get_intention_suggestion

logger = logging.getLogger(__name__)


def _fmt_config_value(v: Any) -> str:
    if v is None:
        return "?"
    if isinstance(v, float):
        s = f"{v:.10f}".rstrip("0").rstrip(".")
        return s if s else "0"
    return str(v)


def _build_loss_function_label(config: dict) -> str:
    tr = config.get("training", {})
    loss_fn = tr.get("loss_function", "?")
    if loss_fn == "bce":
        pos_weight = tr.get("bce_pos_weight")
        if pos_weight is not None and pos_weight != 1.0:
            return f"bce(pos_w={pos_weight})"
    return loss_fn


def _enabled_channel_labels(config: dict) -> List[str]:
    layers = config.get("layers", {})
    labels = []
    for name, spec in layers.items():
        if not spec.get("enabled", False):
            continue
        if name == "rgb":
            labels.append(rgb_channel_label(spec.get("band_indices"), spec.get("bands")))
        else:
            labels.append(name)
    return labels or ["?"]


def build_loss_plot_options(
    config: dict,
    num_train_tiles: int,
    num_val_tiles: int,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
) -> Dict[str, Any]:
    enc = config.get("model", {}).get("encoder", {})
    tr = config.get("training", {})
    da = config.get("data", {})
    loss_label = _build_loss_function_label(config)
    aug_on = da.get("augmentation", False)
    bg_ratio = da.get("background_ratio", 0.0)
    parts = [
        f"arch={config.get('model', {}).get('architecture', '?')}",
        f"drop={_fmt_config_value(config.get('model', {}).get('dropout'))}",
        f"enc={enc.get('name', '?')}",
        f"pretrain={enc.get('pretrained', '?')}",
        f"freeze={enc.get('freeze_encoder', '?')}",
        f"unfreeze_ep={enc.get('unfreeze_after_epoch', '?')}",
        f"dec_drop={_fmt_config_value(config.get('model', {}).get('decoder_dropout'))}",
        f"batch={tr.get('batch_size', '?')}",
        f"ep={tr.get('num_epochs', '?')}",
        f"lr={_fmt_config_value(tr.get('learning_rate'))}",
        f"loss={loss_label}",
        f"tile={da.get('tile_size', '?')}",
        f"train_split={_fmt_config_value(da.get('train_split'))}",
    ]
    extra_lines = ["channels:"]
    extra_lines.extend(f"  + {ch}" for ch in _enabled_channel_labels(config))
    extra_lines.append(f"augmentation: {'on' if aug_on else 'off'}")
    if bg_ratio > 0:
        extra_lines.append(f"background: {bg_ratio:.0%} of train set")
    else:
        extra_lines.append("background: off")
    return {
        "config_summary": " | ".join(parts),
        "config_extra_lines": extra_lines,
        "num_train_tiles": num_train_tiles,
        "num_val_tiles": num_val_tiles,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta if early_stopping_patience else None,
        "freeze_encoder": enc.get("freeze_encoder"),
        "unfreeze_after_epoch": enc.get("unfreeze_after_epoch"),
    }


def prompt_run_intention(trial: Optional[Any]) -> Optional[str]:
    """If trial is None, optionally prompt for run intention and set MLflow tag. Return intention or None."""
    if trial is not None:
        return None
    active = mlflow.active_run()
    if active is not None:
        suggestion = get_intention_suggestion(active.info.experiment_id, active.info.run_id)
        if suggestion:
            logger.info("Suggestion: %s", suggestion)
    try:
        run_intention = input("Run intention (subtitle): ").strip() or None
    except EOFError:
        run_intention = None
    if active is not None and run_intention:
        mlflow.set_tag("run_intention", run_intention)
    return run_intention


def get_loss_plot_path_and_print_run_start(run_name: str) -> Optional[Path]:
    """Call inside mlflow.start_run(). Logs run start, returns loss plot path if file tracking."""
    active = mlflow.active_run()
    if active is None:
        return None
    exp_id = active.info.experiment_id
    run_id = active.info.run_id
    tracking_uri = mlflow.get_tracking_uri()
    logger.info(
        "MLFLOW START experiment_id=%s run_id=%s run_name=%s",
        exp_id, run_id, run_name,
    )
    loss_plot_path = None
    if tracking_uri.startswith("file:"):
        base = tracking_uri.replace("file:", "").rstrip("/")
        plots_dir = Path(base) / str(exp_id) / run_id / "artifacts" / "plots"
        loss_plot_path = plots_dir / "loss.png"
        plots_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Plots (updated each epoch): %s", loss_plot_path)
    logger.info("tracking_uri=%s", tracking_uri)
    return loss_plot_path


def log_run_config_and_trial_metadata(
    config: dict,
    mode: str,
    run_name: str,
    trial: Optional[Any],
    num_params: int,
    trainable_params: int,
    num_train_tiles: int,
    num_val_tiles: int,
    train_subsample_ratio: float,
    architecture: str,
    in_channels: int,
    iou_threshold: float,
    filtered_tiles_path: Path,
    targets_dir: Path,
    val_tiles: List[dict],
) -> None:
    log_training_config(config)
    mlflow.log_param("mode", mode)
    mlflow.log_param("training.seed", config.get("training", {}).get("seed", 42))
    mlflow.log_param("num_params", num_params)
    mlflow.log_param("trainable_params", trainable_params)
    mlflow.log_param("num_train_tiles", num_train_tiles)
    mlflow.log_param("num_val_tiles", num_val_tiles)
    if train_subsample_ratio < 1.0:
        mlflow.log_param("data.train_subsample_ratio", train_subsample_ratio)

    if trial is not None:
        mlflow.set_tag("optuna_trial", str(trial.number))
        mlflow.set_tag("optuna_study", "lobe_detection_hp_tuning")
        for key, value in trial.params.items():
            mlflow.log_param(f"optuna.{key}", value)

    active = mlflow.active_run()
    if trial is not None and active is not None and hasattr(trial, "set_user_attr"):
        try:
            trial.set_user_attr("mlflow_experiment_id", active.info.experiment_id)
            trial.set_user_attr("mlflow_run_id", active.info.run_id)
            trial.set_user_attr("mlflow_run_name", run_name)
            trial.set_user_attr("mlflow_tracking_uri", mlflow.get_tracking_uri())
            trial.set_user_attr("mode", mode)
            trial.set_user_attr("model_architecture", architecture)
            trial.set_user_attr("model_in_channels", in_channels)
            trial.set_user_attr("model_out_channels", int(config["model"].get("out_channels", 1)))
            trial.set_user_attr("training_iou_threshold", float(iou_threshold))
            trial.set_user_attr("filtered_tiles_path", str(filtered_tiles_path))
            trial.set_user_attr("targets_dir", str(targets_dir))
        except Exception:
            logger.debug("Failed to set trial user attributes", exc_info=True)

    mlflow.log_param("model.architecture", architecture)
    if architecture in ("satlaspretrain_unet", "smp_unet"):
        enc_cfg = config["model"].get("encoder", {})
        mlflow.log_param("model.encoder_name", enc_cfg.get("name", "unknown"))
        mlflow.log_param("model.encoder_pretrained", enc_cfg.get("pretrained", False))
        mlflow.log_param("model.encoder_frozen", enc_cfg.get("freeze_encoder", False))
        mlflow.log_param("model.encoder_unfreeze_epoch", enc_cfg.get("unfreeze_after_epoch", 0))



def create_initial_loss_placeholder() -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training started – plot will update after each epoch.")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    mlflow.log_figure(fig, "plots/loss.png")
    plt.close(fig)
