import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import Run

logger = logging.getLogger(__name__)

METRIC_KEYS = ("best_val_iou", "best_val_loss", "best_val_mae", "final_epoch")


@dataclass(frozen=True)
class RunSnapshot:
    run_id: str
    run_name: str
    status: str
    metrics: dict[str, float | None]
    params: dict[str, str]
    source: str = "mlflow"


@dataclass
class ExperimentRunIndex:
    by_name: dict[str, RunSnapshot] = field(default_factory=dict)
    by_id: dict[str, RunSnapshot] = field(default_factory=dict)


def build_experiment_index(
    experiment_name: str,
    tracking_uri: str | None = None,
) -> ExperimentRunIndex:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.error("MLflow experiment not found: %s", experiment_name)
        return ExperimentRunIndex()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=500,
    )
    index = ExperimentRunIndex()
    for run in runs:
        snapshot = _snapshot_from_run(run)
        if snapshot.run_id not in index.by_id:
            index.by_id[snapshot.run_id] = snapshot
        if snapshot.run_name not in index.by_name:
            index.by_name[snapshot.run_name] = snapshot
    return index


def find_run(
    experiment_name: str,
    run_name: str | None = None,
    run_id: str | None = None,
    tracking_uri: str | None = None,
    index: ExperimentRunIndex | None = None,
) -> RunSnapshot | None:
    if index is not None:
        if run_id and run_id in index.by_id:
            return index.by_id[run_id]
        if run_name and run_name in index.by_name:
            return index.by_name[run_name]
        return None

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()

    if run_id:
        try:
            run = client.get_run(run_id)
            return _snapshot_from_run(run)
        except Exception:
            logger.warning("MLflow run id not found: %s", run_id)
            return None

    if not run_name:
        return None

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.error("MLflow experiment not found: %s", experiment_name)
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"attributes.run_name = '{run_name}'",
        order_by=["start_time DESC"],
        max_results=20,
    )
    finished = [r for r in runs if r.info.status == "FINISHED"]
    if not finished:
        if runs:
            return _snapshot_from_run(runs[0])
        return None
    return _snapshot_from_run(finished[0])


def load_rf_baseline_metrics(path: Path) -> RunSnapshot | None:
    if not path.exists():
        logger.warning("RF baseline metrics file not found: %s", path)
        return None
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    metrics = {k: _to_float(raw.get(k)) for k in METRIC_KEYS}
    params = {k: str(v) for k, v in (raw.get("params") or {}).items()}
    return RunSnapshot(
        run_id=str(raw.get("run_id") or "rf_baseline"),
        run_name=str(raw.get("run_name") or "paper1_rf_baseline"),
        status=str(raw.get("status") or "FINISHED"),
        metrics=metrics,
        params=params,
        source="rf_baseline",
    )


def summarize_channels(params: dict[str, str]) -> str:
    enabled: list[str] = []
    for key, value in params.items():
        if not key.startswith("layers.") or not key.endswith(".enabled"):
            continue
        if str(value).lower() not in ("true", "1", "yes"):
            continue
        layer_key = key.split(".")[1]
        enabled.append(layer_key)
    if not enabled:
        return "-"
    ordered = sorted(enabled, key=lambda name: (name != "rgb", name))
    return "+".join(layer_short_name(n) for n in ordered)


def extract_display_fields(params: dict[str, str]) -> dict[str, str]:
    architecture = params.get("model.architecture") or params.get("architecture") or "-"
    encoder = params.get("model.encoder_name")
    if encoder and architecture != "unet":
        architecture = f"{architecture}/{encoder}"
    loss = params.get("training.loss_function") or params.get("loss_function") or "-"
    pos_weight = params.get("training.bce_pos_weight")
    if pos_weight and loss == "bce":
        loss = f"{loss}(pw={pos_weight})"
    return {
        "channels": summarize_channels(params),
        "architecture": architecture,
        "se": _bool_label(params.get("model.use_se")),
        "ppm": _bool_label(params.get("model.use_ppm")),
        "loss": loss,
        "illumination": params.get("data.illumination_filter") or "-",
    }


def layer_short_name(layer_key: str) -> str:
    from src.analysis.ablation_manifest import layer_short_name as _short

    return _short(layer_key)


def _snapshot_from_run(run: Run) -> RunSnapshot:
    metrics = {k: _to_float(run.data.metrics.get(k)) for k in METRIC_KEYS}
    params = dict(run.data.params or {})
    return RunSnapshot(
        run_id=run.info.run_id,
        run_name=run.info.run_name or run.info.run_id[:8],
        status=run.info.status,
        metrics=metrics,
        params=params,
    )


def _bool_label(value: str | None) -> str:
    if value is None:
        return "-"
    return "yes" if str(value).lower() in ("true", "1", "yes") else "no"


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
