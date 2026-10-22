from pathlib import Path
from typing import Any

from src.analysis.ablation_manifest import AblationManifest, AblationRow, AblationTable
from src.analysis.mlflow_run_lookup import (
    ExperimentRunIndex,
    RunSnapshot,
    build_experiment_index,
    extract_display_fields,
    find_run,
    load_rf_baseline_metrics,
)


def resolve_row_snapshot(
    row: AblationRow,
    experiment_name: str,
    project_root: Path,
    tracking_uri: str | None = None,
    index: ExperimentRunIndex | None = None,
) -> RunSnapshot | None:
    if row.source == "rf_baseline":
        rf_path = project_root / "data" / "paper1_results" / "rf_baseline_metrics.json"
        custom = row.extra.get("rf_metrics_path")
        if custom:
            rf_path = project_root / str(custom)
        return load_rf_baseline_metrics(rf_path)

    return find_run(
        experiment_name=experiment_name,
        run_name=row.run_name,
        run_id=row.mlflow_run_id,
        tracking_uri=tracking_uri,
        index=index,
    )


def build_table_rows(
    table: AblationTable,
    experiment_name: str,
    project_root: Path,
    tracking_uri: str | None = None,
    index: ExperimentRunIndex | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in table.rows:
        snapshot = resolve_row_snapshot(
            spec, experiment_name, project_root, tracking_uri, index=index,
        )
        rows.append(_row_to_record(spec, snapshot))
    return rows


def build_all_tables(
    manifest: AblationManifest,
    project_root: Path,
    table_names: list[str] | None = None,
    tracking_uri: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    names = table_names or list(manifest.tables.keys())
    missing = [n for n in names if n not in manifest.tables]
    if missing:
        raise KeyError(f"Unknown table(s): {', '.join(missing)}")

    index = build_experiment_index(manifest.experiment_name, tracking_uri)
    return {
        name: build_table_rows(
            manifest.tables[name],
            manifest.experiment_name,
            project_root,
            tracking_uri,
            index=index,
        )
        for name in names
    }


def _row_to_record(spec: AblationRow, snapshot: RunSnapshot | None) -> dict[str, Any]:
    if snapshot is None:
        return {
            "run_label": spec.run_label,
            "channels": "-",
            "architecture": "-",
            "se": "-",
            "ppm": "-",
            "loss": "-",
            "illumination": "-",
            "best_val_iou": None,
            "best_val_loss": None,
            "best_val_mae": None,
            "final_epoch": None,
            "mlflow_run_id": spec.mlflow_run_id or "-",
            "status": "missing",
        }

    display = extract_display_fields(snapshot.params)
    return {
        "run_label": spec.run_label,
        **display,
        "best_val_iou": snapshot.metrics.get("best_val_iou"),
        "best_val_loss": snapshot.metrics.get("best_val_loss"),
        "best_val_mae": snapshot.metrics.get("best_val_mae"),
        "final_epoch": snapshot.metrics.get("final_epoch"),
        "mlflow_run_id": snapshot.run_id,
        "status": snapshot.status,
    }
