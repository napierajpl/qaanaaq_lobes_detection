#!/usr/bin/env python3
"""
Export paper ablation tables from MLflow runs defined in a manifest YAML.

Usage:
    poetry run python scripts/export_ablation_tables.py
    poetry run python scripts/export_ablation_tables.py --tables channel_ablation module_ablation
    poetry run python scripts/export_ablation_tables.py --manifest configs/experiments/paper1_ablation_manifest.yaml
"""

import argparse
import logging
from pathlib import Path

from src.analysis.ablation_manifest import load_manifest, validate_manifest
from src.analysis.table_builder import build_all_tables
from src.analysis.table_export import export_table_bundle
from src.utils.path_utils import get_project_root

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = "configs/experiments/paper1_ablation_manifest.yaml"


def main() -> None:
    project_root = get_project_root(Path(__file__))
    parser = argparse.ArgumentParser(description="Export paper ablation tables")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / DEFAULT_MANIFEST,
        help="Path to ablation manifest YAML",
    )
    parser.add_argument(
        "--tables",
        nargs="+",
        default=["all"],
        help="Table names from manifest, or 'all'",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override manifest output_dir (relative to project root unless absolute)",
    )
    parser.add_argument(
        "--no-highlight-best",
        action="store_true",
        help="Do not bold best IoU in markdown/LaTeX",
    )
    args = parser.parse_args()

    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path

    manifest = load_manifest(manifest_path)
    for warning in validate_manifest(manifest):
        logger.warning("Manifest: %s", warning)

    if args.tables == ["all"]:
        table_names = list(manifest.tables.keys())
    else:
        table_names = args.tables

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = project_root / manifest.output_dir
    elif not output_dir.is_absolute():
        output_dir = project_root / output_dir

    tracking_uri = f"file:{project_root / 'mlruns'}"
    tables_data = build_all_tables(
        manifest,
        project_root,
        table_names=table_names,
        tracking_uri=tracking_uri,
    )

    highlight_best = not args.no_highlight_best
    written: list[Path] = []
    for name, rows in tables_data.items():
        table = manifest.tables[name]
        paths = export_table_bundle(
            table,
            rows,
            output_dir,
            highlight_best=highlight_best,
        )
        missing = sum(1 for r in rows if r.get("status") == "missing")
        logger.info(
            "Exported table '%s' (%d rows, %d missing) -> %s",
            name,
            len(rows),
            missing,
            output_dir / name,
        )
        written.extend(paths.values())

    print(f"\nExported {len(table_names)} table(s) to {output_dir}")
    for path in sorted(written):
        print(f"  {path.relative_to(project_root)}")


if __name__ == "__main__":
    main()
