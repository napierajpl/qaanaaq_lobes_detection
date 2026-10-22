from pathlib import Path

import pytest
import yaml

from src.analysis.ablation_manifest import (
    DEFAULT_COLUMNS,
    load_manifest,
    validate_manifest,
)
from src.analysis.mlflow_run_lookup import RunSnapshot, extract_display_fields, summarize_channels
from src.analysis.table_builder import _row_to_record
from src.analysis.ablation_manifest import AblationRow
from src.analysis.table_export import export_csv, export_latex, export_markdown


SAMPLE_MANIFEST = """
version: 1
experiment_name: lobe_detection
output_dir: data/paper1_results
tables:
  module_ablation:
    caption: "SE and PPM ablation"
    label: tab:module_ablation
    rows:
      - run_label: "Baseline"
        run_name: exp_17_slope_geometry_full
      - run_label: "+ SE + PPM"
        run_name: exp_16_se_ppm
"""


class TestLoadManifest:
    def test_loads_tables_and_rows(self, tmp_path: Path):
        path = tmp_path / "manifest.yaml"
        path.write_text(SAMPLE_MANIFEST, encoding="utf-8")
        manifest = load_manifest(path)
        assert manifest.experiment_name == "lobe_detection"
        assert "module_ablation" in manifest.tables
        table = manifest.tables["module_ablation"]
        assert len(table.rows) == 2
        assert table.rows[0].run_label == "Baseline"
        assert table.columns == DEFAULT_COLUMNS

    def test_validate_warns_on_missing_run_identifiers(self, tmp_path: Path):
        raw = yaml.safe_load(SAMPLE_MANIFEST)
        raw["tables"]["module_ablation"]["rows"].append({"run_label": "bad row"})
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.dump(raw), encoding="utf-8")
        manifest = load_manifest(path)
        warnings = validate_manifest(manifest)
        assert any("bad row" in w for w in warnings)


class TestSummarizeChannels:
    def test_lists_enabled_layers(self):
        params = {
            "layers.rgb.enabled": "True",
            "layers.segmentation.enabled": "True",
            "layers.slope_stripes.enabled": "True",
            "layers.dem.enabled": "False",
        }
        assert summarize_channels(params) == "RGB+seg+stripes"

    def test_returns_dash_when_none_enabled(self):
        assert summarize_channels({}) == "-"


class TestRowToRecord:
    def test_missing_snapshot(self):
        row = AblationRow(run_label="Test")
        record = _row_to_record(row, None)
        assert record["status"] == "missing"
        assert record["best_val_iou"] is None

    def test_filled_snapshot(self):
        row = AblationRow(run_label="Test")
        snapshot = RunSnapshot(
            run_id="abc123",
            run_name="exp_test",
            status="FINISHED",
            metrics={
                "best_val_iou": 0.228,
                "best_val_loss": 0.45,
                "best_val_mae": 0.12,
                "final_epoch": 43,
            },
            params={
                "layers.rgb.enabled": "True",
                "layers.segmentation.enabled": "True",
                "model.architecture": "satlaspretrain_unet",
                "model.encoder_name": "resnet50",
                "model.use_se": "True",
                "model.use_ppm": "True",
                "training.loss_function": "bce_dice",
                "data.illumination_filter": "sun",
            },
        )
        record = _row_to_record(row, snapshot)
        assert record["best_val_iou"] == 0.228
        assert record["channels"] == "RGB+seg"
        assert record["se"] == "yes"
        assert record["status"] == "FINISHED"


class TestTableExport:
    def test_csv_markdown_latex_roundtrip(self, tmp_path: Path):
        from src.analysis.ablation_manifest import AblationTable

        table = AblationTable(
            name="demo",
            caption="Demo table",
            label="tab:demo",
            columns=["run_label", "best_val_iou", "status"],
            rows=[],
        )
        rows = [
            {"run_label": "A", "best_val_iou": 0.20, "status": "FINISHED"},
            {"run_label": "B", "best_val_iou": 0.25, "status": "FINISHED"},
        ]
        csv_path = tmp_path / "demo.csv"
        md_path = tmp_path / "demo.md"
        tex_path = tmp_path / "demo.tex"
        export_csv(rows, table.columns, csv_path)
        export_markdown(table, rows, md_path)
        export_latex(table, rows, tex_path)

        csv_text = csv_path.read_text(encoding="utf-8")
        assert "0.2500" in csv_text
        md_text = md_path.read_text(encoding="utf-8")
        assert "**0.2500**" in md_text
        tex_text = tex_path.read_text(encoding="utf-8")
        assert "\\textbf{0.2500}" in tex_text
        assert "\\caption{Demo table}" in tex_text


class TestExtractDisplayFields:
    def test_architecture_includes_encoder(self):
        fields = extract_display_fields(
            {
                "model.architecture": "satlaspretrain_unet",
                "model.encoder_name": "resnet50",
                "training.loss_function": "bce",
            }
        )
        assert fields["architecture"] == "satlaspretrain_unet/resnet50"
