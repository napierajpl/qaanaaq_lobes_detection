#!/usr/bin/env python3
"""Add is_white to an existing tile_registry.json without re-running create_tile_registry."""

import logging
import sys
from pathlib import Path

from src.map_overlays.tile_registry import TileRegistry
from src.utils.path_utils import get_project_root, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def main() -> None:
    project_root = get_project_root(Path(__file__))
    import argparse
    parser = argparse.ArgumentParser(
        description="Add is_white flag to each tile in an existing tile_registry.json.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="Path to tile_registry.json",
    )
    parser.add_argument(
        "--rgb-dir",
        type=Path,
        required=True,
        help="Directory containing RGB tiles",
    )
    parser.add_argument(
        "--white-threshold",
        type=float,
        default=0.95,
        help="Fraction of white pixels above which a tile is marked white (default: 0.95)",
    )
    args = parser.parse_args()

    registry_path = resolve_path(args.registry, project_root)
    rgb_dir = resolve_path(args.rgb_dir, project_root)
    if not registry_path.exists():
        print(f"Error: registry not found: {registry_path}")
        sys.exit(1)
    if not rgb_dir.is_dir():
        print(f"Error: RGB dir not found: {rgb_dir}")
        sys.exit(1)

    registry = TileRegistry(registry_path, source_raster_path=None)
    registry.add_whiteness_info(rgb_dir, white_threshold=args.white_threshold)
    registry.save()
    print(f"Updated {registry_path} with whiteness info from {rgb_dir}")


if __name__ == "__main__":
    main()
