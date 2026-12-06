#!/usr/bin/env python3
"""Resample a raster to match another raster's grid, or by a scale factor (e.g. 0.5 = half the pixels per side)."""

from pathlib import Path

from src.data_processing.raster_resample import resample_raster_to_scale
from src.data_processing.raster_utils import resample_raster_to_match
from src.utils.cli_utils import BaseCLIParser
from src.utils.path_utils import get_project_root, resolve_path
import rasterio.warp


def main():
    """Resample raster to match reference raster."""
    project_root = get_project_root(Path(__file__))

    parser = BaseCLIParser(
        description="Resample a raster to match another raster's grid (-r) or by a scale factor (--scale)",
        project_root=project_root,
    )

    parser.parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Input raster file to resample",
    )

    grid = parser.parser.add_mutually_exclusive_group(required=True)
    grid.add_argument(
        "-r",
        "--reference",
        type=Path,
        help="Reference raster to match (transform, CRS, dimensions)",
    )
    grid.add_argument(
        "--scale",
        type=float,
        help="Scale factor on pixel count per side; 0.5 doubles the pixel size (0.2 m -> 0.4 m)",
    )

    parser.parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output resampled raster file",
    )

    parser.parser.add_argument(
        "--method",
        type=str,
        default="bilinear",
        choices=["nearest", "bilinear", "cubic", "average"],
        help="Resampling method (default: bilinear)",
    )

    parser.set_epilog("""
Examples:
  # Resample DEM to match RGB raster resolution
  python scripts/resample_raster.py -i dem.tif -r rgb.tif -o dem_resampled.tif

  # Use nearest neighbor for categorical data
  python scripts/resample_raster.py -i input.tif -r reference.tif -o output.tif --method nearest

  # Halve the resolution (0.2 m -> 0.4 m per pixel), averaging 2x2 blocks
  python scripts/resample_raster.py -i rgb_0_2m.tif --scale 0.5 -o rgb_0_4m.tif --method average
    """)

    args = parser.parse_args()

    method_map = {
        "nearest": rasterio.warp.Resampling.nearest,
        "bilinear": rasterio.warp.Resampling.bilinear,
        "cubic": rasterio.warp.Resampling.cubic,
        "average": rasterio.warp.Resampling.average,
    }

    input_path = resolve_path(args.input, project_root)
    output_path = resolve_path(args.output, project_root)

    print(f"Input raster: {input_path}")
    print(f"Output raster: {output_path}")
    print(f"Resampling method: {args.method}")

    if args.scale is not None:
        print(f"Scale factor: {args.scale}")
        result_path = resample_raster_to_scale(
            input_path, output_path, scale=args.scale, resampling=method_map[args.method],
        )
    else:
        reference_path = resolve_path(args.reference, project_root)
        print(f"Reference raster: {reference_path}")
        result_path = resample_raster_to_match(
            input_raster_path=input_path,
            reference_raster_path=reference_path,
            output_raster_path=output_path,
            resampling_method=method_map[args.method],
        )

    print(f"Resampled raster saved: {result_path}")


if __name__ == "__main__":
    main()
