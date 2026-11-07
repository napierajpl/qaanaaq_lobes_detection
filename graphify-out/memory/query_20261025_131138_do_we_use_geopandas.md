---
type: "query"
date: "2026-10-25T13:11:38.511759+00:00"
question: "Do we use geopandas?"
contributor: "graphify"
source_nodes: ["Rasterizer", "GeoDataFrame", "extract_boundaries_from_raster", "write_boundaries_vector"]
---

# Q: Do we use geopandas?

## Answer

Expanded via vocab: [geo, vector, polygons, geometries, frame, geospatial]. Yes. geopandas ^0.14.0. Rasterizer loads and reprojects lobe vectors. boundary_extraction builds and writes valid-data polygons. boundary_tile_filter, illumination tags, shadow-mask classification, shapefile overlays, and synthetic parenthesis placement read or write GeoDataFrames.

## Source Nodes

- Rasterizer
- GeoDataFrame
- extract_boundaries_from_raster
- write_boundaries_vector
