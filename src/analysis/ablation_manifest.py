from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AblationRow:
    run_label: str
    run_name: str | None = None
    experiment_yaml: str | None = None
    mlflow_run_id: str | None = None
    source: str | None = None
    skip_run: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AblationTable:
    name: str
    caption: str
    label: str
    columns: list[str]
    rows: list[AblationRow]


@dataclass(frozen=True)
class AblationManifest:
    version: int
    experiment_name: str
    output_dir: str
    tables: dict[str, AblationTable]


DEFAULT_COLUMNS = [
    "run_label",
    "channels",
    "architecture",
    "se",
    "ppm",
    "loss",
    "illumination",
    "best_val_iou",
    "best_val_loss",
    "best_val_mae",
    "final_epoch",
    "mlflow_run_id",
    "status",
]

_LAYER_SHORT_NAMES = {
    "rgb": "RGB",
    "dem": "DEM",
    "slope": "slope",
    "segmentation": "seg",
    "slope_stripes": "stripes",
    "surface_roughness": "rough",
    "surface_roughness_5": "rough5",
    "surface_roughness_11": "rough11",
    "surface_roughness_21": "rough21",
    "slope_magnitude_dem": "slope_mag",
    "slope_aspect_sin": "asp_sin",
    "slope_aspect_cos": "asp_cos",
    "illumination_flag": "illum_flag",
}


def load_manifest(path: Path) -> AblationManifest:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    tables_raw = raw.get("tables") or {}
    tables: dict[str, AblationTable] = {}
    for table_name, table_cfg in tables_raw.items():
        if not isinstance(table_cfg, dict):
            raise ValueError(f"Table '{table_name}' must be a mapping")
        rows = [_parse_row(row_cfg) for row_cfg in table_cfg.get("rows") or []]
        tables[table_name] = AblationTable(
            name=table_name,
            caption=str(table_cfg.get("caption") or table_name.replace("_", " ").title()),
            label=str(table_cfg.get("label") or f"tab:{table_name}"),
            columns=list(table_cfg.get("columns") or DEFAULT_COLUMNS),
            rows=rows,
        )

    return AblationManifest(
        version=int(raw.get("version") or 1),
        experiment_name=str(raw.get("experiment_name") or "lobe_detection"),
        output_dir=str(raw.get("output_dir") or "data/paper1_results"),
        tables=tables,
    )


def validate_manifest(manifest: AblationManifest) -> list[str]:
    warnings: list[str] = []
    for table in manifest.tables.values():
        seen_in_table: set[str] = set()
        for row in table.rows:
            if not row.run_label:
                warnings.append(f"Table '{table.name}': row missing run_label")
            if row.source == "rf_baseline":
                continue
            if not row.run_name and not row.mlflow_run_id:
                warnings.append(
                    f"Table '{table.name}' row '{row.run_label}': "
                    "needs run_name or mlflow_run_id"
                )
            if row.run_name:
                if row.run_name in seen_in_table:
                    warnings.append(
                        f"Table '{table.name}': duplicate run_name '{row.run_name}'"
                    )
                seen_in_table.add(row.run_name)
    return warnings


def _parse_row(raw: dict[str, Any]) -> AblationRow:
    if not isinstance(raw, dict):
        raise ValueError("Each manifest row must be a mapping")
    known = {
        "run_label",
        "run_name",
        "experiment_yaml",
        "mlflow_run_id",
        "source",
        "skip_run",
    }
    extra = {k: v for k, v in raw.items() if k not in known}
    return AblationRow(
        run_label=str(raw["run_label"]),
        run_name=raw.get("run_name"),
        experiment_yaml=raw.get("experiment_yaml"),
        mlflow_run_id=raw.get("mlflow_run_id"),
        source=raw.get("source"),
        skip_run=bool(raw.get("skip_run", False)),
        extra=extra,
    )


def layer_short_name(layer_key: str) -> str:
    return _LAYER_SHORT_NAMES.get(layer_key, layer_key)
