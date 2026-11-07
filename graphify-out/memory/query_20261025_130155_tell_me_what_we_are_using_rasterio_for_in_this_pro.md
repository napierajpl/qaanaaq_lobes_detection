---
type: "query"
date: "2026-10-25T13:01:55.458243+00:00"
question: "tell me what we are using rasterio for in this project?"
contributor: "graphify"
source_nodes: ["Rasterizer", "RasterCropper", "LayerRegistry", "mosaic_predictor.py"]
---

# Q: tell me what we are using rasterio for in this project?

## Answer

Expanded from original query via vocab: [raster, rasterize, gdal, tiff, crs, window, mosaic, reproject, band, mask, dataset, read]. Rasterio is the GeoTIFF I/O layer. Rasterizer burns lobe polygons to GeoTIFF via rasterio.features.rasterize. RasterCropper crops windows, converts world to pixel, and reprojects. Tiler and preprocessing write windowed GeoTIFF tiles. LayerRegistry and the dataloader read training tiles. Mosaic predictor reads source CRS/transform and writes the prediction mosaic. Boundary extraction uses rasterio.features.shapes.

## Source Nodes

- Rasterizer
- RasterCropper
- LayerRegistry
- mosaic_predictor.py
