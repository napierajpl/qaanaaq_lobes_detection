# Graph Report - qaanaaq_lobes_detection  (2026-10-22)

## Corpus Check
- 158 files · ~72,440 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1748 nodes · 3995 edges · 116 communities (100 shown, 16 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 434 edges (avg confidence: 0.53)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1c15fd8e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]
- [[_COMMUNITY_Community 10|Community 10]]
- [[_COMMUNITY_Community 11|Community 11]]
- [[_COMMUNITY_Community 12|Community 12]]
- [[_COMMUNITY_Community 13|Community 13]]
- [[_COMMUNITY_Community 14|Community 14]]
- [[_COMMUNITY_Community 15|Community 15]]
- [[_COMMUNITY_Community 16|Community 16]]
- [[_COMMUNITY_Community 17|Community 17]]
- [[_COMMUNITY_Community 18|Community 18]]
- [[_COMMUNITY_Community 19|Community 19]]
- [[_COMMUNITY_Community 20|Community 20]]
- [[_COMMUNITY_Community 21|Community 21]]
- [[_COMMUNITY_Community 22|Community 22]]
- [[_COMMUNITY_Community 23|Community 23]]
- [[_COMMUNITY_Community 24|Community 24]]
- [[_COMMUNITY_Community 25|Community 25]]
- [[_COMMUNITY_Community 26|Community 26]]
- [[_COMMUNITY_Community 27|Community 27]]
- [[_COMMUNITY_Community 28|Community 28]]
- [[_COMMUNITY_Community 29|Community 29]]
- [[_COMMUNITY_Community 30|Community 30]]
- [[_COMMUNITY_Community 31|Community 31]]
- [[_COMMUNITY_Community 32|Community 32]]
- [[_COMMUNITY_Community 33|Community 33]]
- [[_COMMUNITY_Community 34|Community 34]]
- [[_COMMUNITY_Community 35|Community 35]]
- [[_COMMUNITY_Community 36|Community 36]]
- [[_COMMUNITY_Community 37|Community 37]]
- [[_COMMUNITY_Community 38|Community 38]]
- [[_COMMUNITY_Community 39|Community 39]]
- [[_COMMUNITY_Community 40|Community 40]]
- [[_COMMUNITY_Community 41|Community 41]]
- [[_COMMUNITY_Community 42|Community 42]]
- [[_COMMUNITY_Community 43|Community 43]]
- [[_COMMUNITY_Community 44|Community 44]]
- [[_COMMUNITY_Community 45|Community 45]]
- [[_COMMUNITY_Community 46|Community 46]]
- [[_COMMUNITY_Community 47|Community 47]]
- [[_COMMUNITY_Community 48|Community 48]]
- [[_COMMUNITY_Community 49|Community 49]]
- [[_COMMUNITY_Community 50|Community 50]]
- [[_COMMUNITY_Community 51|Community 51]]
- [[_COMMUNITY_Community 52|Community 52]]
- [[_COMMUNITY_Community 53|Community 53]]
- [[_COMMUNITY_Community 54|Community 54]]
- [[_COMMUNITY_Community 55|Community 55]]
- [[_COMMUNITY_Community 56|Community 56]]
- [[_COMMUNITY_Community 57|Community 57]]
- [[_COMMUNITY_Community 58|Community 58]]
- [[_COMMUNITY_Community 59|Community 59]]
- [[_COMMUNITY_Community 60|Community 60]]
- [[_COMMUNITY_Community 61|Community 61]]
- [[_COMMUNITY_Community 62|Community 62]]
- [[_COMMUNITY_Community 63|Community 63]]
- [[_COMMUNITY_Community 64|Community 64]]
- [[_COMMUNITY_Community 65|Community 65]]
- [[_COMMUNITY_Community 66|Community 66]]
- [[_COMMUNITY_Community 67|Community 67]]
- [[_COMMUNITY_Community 68|Community 68]]
- [[_COMMUNITY_Community 69|Community 69]]
- [[_COMMUNITY_Community 70|Community 70]]
- [[_COMMUNITY_Community 71|Community 71]]
- [[_COMMUNITY_Community 72|Community 72]]
- [[_COMMUNITY_Community 73|Community 73]]
- [[_COMMUNITY_Community 74|Community 74]]
- [[_COMMUNITY_Community 75|Community 75]]
- [[_COMMUNITY_Community 76|Community 76]]
- [[_COMMUNITY_Community 77|Community 77]]
- [[_COMMUNITY_Community 78|Community 78]]
- [[_COMMUNITY_Community 79|Community 79]]
- [[_COMMUNITY_Community 80|Community 80]]
- [[_COMMUNITY_Community 81|Community 81]]
- [[_COMMUNITY_Community 82|Community 82]]
- [[_COMMUNITY_Community 83|Community 83]]
- [[_COMMUNITY_Community 84|Community 84]]
- [[_COMMUNITY_Community 85|Community 85]]
- [[_COMMUNITY_Community 86|Community 86]]
- [[_COMMUNITY_Community 87|Community 87]]
- [[_COMMUNITY_Community 88|Community 88]]
- [[_COMMUNITY_Community 89|Community 89]]
- [[_COMMUNITY_Community 90|Community 90]]
- [[_COMMUNITY_Community 91|Community 91]]
- [[_COMMUNITY_Community 92|Community 92]]
- [[_COMMUNITY_Community 93|Community 93]]
- [[_COMMUNITY_Community 94|Community 94]]
- [[_COMMUNITY_Community 95|Community 95]]
- [[_COMMUNITY_Community 97|Community 97]]
- [[_COMMUNITY_Community 98|Community 98]]
- [[_COMMUNITY_Community 105|Community 105]]
- [[_COMMUNITY_Community 106|Community 106]]
- [[_COMMUNITY_Community 107|Community 107]]
- [[_COMMUNITY_Community 108|Community 108]]
- [[_COMMUNITY_Community 109|Community 109]]
- [[_COMMUNITY_Community 110|Community 110]]
- [[_COMMUNITY_Community 112|Community 112]]
- [[_COMMUNITY_Community 113|Community 113]]
- [[_COMMUNITY_Community 114|Community 114]]
- [[_COMMUNITY_Community 115|Community 115]]

## God Nodes (most connected - your core abstractions)
1. `get_project_root()` - 104 edges
2. `LayerRegistry` - 101 edges
3. `resolve_path()` - 95 edges
4. `TileRegistry` - 42 edges
5. `train_model_with_config()` - 36 edges
6. `TileFilter` - 35 edges
7. `run_training_loop()` - 32 edges
8. `Tiler` - 30 edges
9. `DiceLoss` - 30 edges
10. `IoULoss` - 29 edges

## Surprising Connections (you probably didn't know these)
- `_auto_balanced_illumination_weights()` --calls--> `Counter`  [INFERRED]
  src/training/dataloader.py → scripts/eval_val_per_illumination.py
- `Path` --uses--> `Tiler`  [INFERRED]
  scripts/generate_synthetic_parenthesis_from_raster.py → src/data_processing/tiling.py
- `Path` --uses--> `TileRegistry`  [INFERRED]
  scripts/generate_synthetic_parenthesis_from_raster.py → src/map_overlays/tile_registry.py
- `ndarray` --uses--> `Tiler`  [INFERRED]
  scripts/generate_synthetic_parenthesis_from_raster.py → src/data_processing/tiling.py
- `ndarray` --uses--> `TileRegistry`  [INFERRED]
  scripts/generate_synthetic_parenthesis_from_raster.py → src/map_overlays/tile_registry.py

## Import Cycles
- None detected.

## Communities (116 total, 16 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.06
Nodes (45): _compute_pixel_bbox(), _offset_transform(), Predict all tiles in a region and stitch into a single georeferenced GeoTIFF., Fallback: batch_size>1 still processes one-at-a-time for simplicity., _read_source_geo(), tqdm(), compute_statistics(), normalize_rgb() (+37 more)

### Community 1 - "Community 1"
Cohesion: 0.16
Nodes (13): Counter, _auto_balanced_illumination_weights(), build_train_sampler(), compute_illumination_sample_weights(), _illumination_bucket(), Bucket key used to balance the training set. Tiles without an     illumination t, Compute per-bucket weights so that sun / shadow / mixed / ambiguous     lobes ar, Return (per-sample weights, per-bucket weights actually used).      sampler_cfg (+5 more)

### Community 2 - "Community 2"
Cohesion: 0.06
Nodes (34): datetime, main(), objective(), Main function for hyperparameter tuning., Optuna objective function for hyperparameter optimization.      Args:         tr, Path, Study, Path (+26 more)

### Community 3 - "Community 3"
Cohesion: 0.08
Nodes (46): compute_cell_means(), draw_10x10_grid(), make_six_panel(), param_to_str(), Shared plotting helpers for slope-stripes sanity and parameter-sweep scripts., _compute_block_gabor(), _compute_block_structure_tensor(), create_slope_stripes_channel_raster() (+38 more)

### Community 4 - "Community 4"
Cohesion: 0.20
Nodes (29): Any, DataLoader, device, LayerRegistry, Module, Optimizer, Path, ValidationResult (+21 more)

### Community 5 - "Community 5"
Cohesion: 0.14
Nodes (18): rasterize_vector(), Rasterizer, Write raster array to GeoTIFF file., Rasterizes vector geometries to raster format., Rasterize a vector layer to a GeoTIFF file.          Args:             vector, Convenience function for rasterizing vectors.      Args:         vector_path:, Initialize rasterizer with default settings.          Args:             burn_, Load and validate vector file. (+10 more)

### Community 6 - "Community 6"
Cohesion: 0.12
Nodes (17): _crop_step(), _derived_layer_steps(), dev_steps(), _filter_step(), _load_pipeline_config(), PipelineRunner, production_steps(), _tiling_steps() (+9 more)

### Community 7 - "Community 7"
Cohesion: 0.13
Nodes (15): main(), main(), compute_baseline_metrics(), main(), Path, Compute baseline metrics for different naive strategies.      Args:         f, main(), Create slope-stripes channel raster: one band (texture strength × slope alignmen (+7 more)

### Community 8 - "Community 8"
Cohesion: 0.22
Nodes (15): Path, train_model_with_config(), Any, device, LayerRegistry, Module, Path, load_best_checkpoint() (+7 more)

### Community 9 - "Community 9"
Cohesion: 0.31
Nodes (9): Any, Path, _json_safe_metrics_history(), plot_loss_from_manifest_metrics(), Warm-start / resume: manifest JSON next to checkpoints for inspection and resume, Build loss+LR figure from metrics_history (same style as training)., read_warm_start_manifest(), _rel_to_project() (+1 more)

### Community 10 - "Community 10"
Cohesion: 0.23
Nodes (13): Map overlay utilities for tile visualization and registry management., _generate_qml_style_file(), _generate_qml_style_file_by_split(), _generate_qml_style_file_by_train_usage(), generate_tile_index_shapefile(), _load_qml_template(), Shapefile generation for tile visualization in QGIS., Return train_usage: lobe_train, lobe_val, lobe_test, background_train, or empty. (+5 more)

### Community 11 - "Community 11"
Cohesion: 0.28
Nodes (12): Tile Registry: Single source of truth for tile metadata.  This module provides a, Path, _background_cache_fingerprint(), _background_candidates_cache_path(), get_background_candidates(), _get_non_white_ids_from_registry(), is_tile_rgb_all_white(), _load_background_candidates_cache() (+4 more)

### Community 12 - "Community 12"
Cohesion: 0.06
Nodes (37): Tiling utilities for creating overlapping tiles from raster images., Extract a tile from raster., Generate tile filename with zero-padded index., Tile a raster into overlapping tiles.          Args:             input_raster, Creates overlapping tiles from raster images., Initialize tiler.          Args:             tile_size: Size of each tile in, Calculate tile grid coordinates.          Ensures all tiles are full-size (til, Tiler (+29 more)

### Community 13 - "Community 13"
Cohesion: 0.23
Nodes (15): _draw_shapes_on_raster(), _filter_tiles_by_target_coverage(), generate_from_raster(), main(), _placement_candidates(), ndarray, Path, Generate synthetic parenthesis dataset from full raster: embed shapes inside bou (+7 more)

### Community 14 - "Community 14"
Cohesion: 0.19
Nodes (18): compute_iou(), compute_iou_per_sample(), compute_mae(), compute_rmse(), Evaluation metrics for model performance., Compute Mean Absolute Error.      Args:         pred: Predicted values         t, Compute Root Mean Squared Error.      Args:         pred: Predicted values, Compute Intersection over Union for lobe pixels.      Args:         pred: Predic (+10 more)

### Community 15 - "Community 15"
Cohesion: 0.10
Nodes (15): Tile filtering utilities for data quality control., Filters tiles based on data quality criteria., Print filtering summary statistics., TileFilter, Test filtering tile pairs., Test filtering with valid RGB and target tiles., Test filtering excludes empty RGB tiles., Test filtering excludes background-only tiles when configured. (+7 more)

### Community 16 - "Community 16"
Cohesion: 0.12
Nodes (16): ABC, create_derived_layer_raster(), DemAspectCosTransform, DerivedLayerTransform, _global_normalize_raster(), Derived-layer transforms: config-driven raster transformations with chunked I/O., Chunked raster creation for any derived layer transform.      Opens all input, Two-pass global normalization: find max, then divide all values. (+8 more)

### Community 17 - "Community 17"
Cohesion: 0.12
Nodes (17): create_model(), Model factory for creating different architectures., Create model based on configuration.      Args:         config: Model configu, Model architectures for lobe detection., Unfreeze encoder parameters for fine-tuning., U-Net architecture with SatlasPretrain pretrained encoder.      Supports ResNet5, SatlasPretrainUNet, main() (+9 more)

### Community 18 - "Community 18"
Cohesion: 0.06
Nodes (33): create_vrt_stack(), crop_raster(), generate_proximity_map(), Raster processing utilities for geospatial operations., Convenience function for generating proximity maps.      Args:         input_ras, Convenience function for cropping rasters.      Args:         input_raster_path:, Convenience function for creating VRT stacks.      Args:         raster_paths: L, Resample a raster to match another raster's transform, CRS, and dimensions. (+25 more)

### Community 19 - "Community 19"
Cohesion: 0.12
Nodes (9): BCELossWithPosWeight, BCEPlusSoftDiceLoss, BCE for probability predictions in [0, 1] with extra weight on positive (lobe) p, Weighted BCE + soft Dice (differentiable) for binary segmentation., create_criterion(), Create loss criterion from training config.      Args:         training_config:, TestCreateCriterionBinaryMode, TestCreateCriterionSupported (+1 more)

### Community 20 - "Community 20"
Cohesion: 0.07
Nodes (29): ProximityMapGenerator, RasterCropper, Crops raster images from specified coordinates and dimensions., Load raster file and return dataset reader., Convert world coordinates to pixel coordinates., Generates proximity maps from binary rasters using distance transforms., Create transform for cropped raster with exact top-left coordinates., Calculate crop window in pixel coordinates.          Args:             top_left_ (+21 more)

### Community 21 - "Community 21"
Cohesion: 0.18
Nodes (6): BinaryACLLoss, Smooth L1 Loss (Huber Loss) for regression., Gully-ERFNet-style ACL for binary sigmoid outputs: λ·soft Dice + (1−λ)·binary fo, SmoothL1Loss, TestBinaryACLLoss, TestSmoothL1Loss

### Community 22 - "Community 22"
Cohesion: 0.16
Nodes (17): _build_model(), _build_val_loader(), _channel_labels(), _ChannelShuffleWrapper, _deep_merge(), _extract_per_illum(), _format_header(), _format_row() (+9 more)

### Community 23 - "Community 23"
Cohesion: 0.24
Nodes (14): _build_model(), _build_val_loader(), _deep_merge(), _illumination_breakdown(), _load_merged_config(), main(), _parse_args(), DataLoader (+6 more)

### Community 24 - "Community 24"
Cohesion: 0.18
Nodes (14): dev_data_ready(), make_minimal_config(), project_root(), project_root(), End-to-end tests: minimal data preparation, HP tuning, and training.  Requires d, Run data preparation (--dev) then minimal training. Skips if raw data missing., Run training for 1 epoch on dev data and check MLflow run and metrics., Run one Optuna trial (1 epoch) on dev data and check study result. (+6 more)

### Community 25 - "Community 25"
Cohesion: 0.18
Nodes (7): _bound_proximity(), Classic U-Net architecture for semantic segmentation.      Simple baseline model, UNet, Tensor, TestBoundProximity, TestFactoryOutputActivation, TestUNetOutputInRange

### Community 26 - "Community 26"
Cohesion: 0.32
Nodes (17): Any, Module, _create_acl(), _create_acl_v2(), _create_bce(), _create_bce_dice(), _create_combined(), _create_dice() (+9 more)

### Community 27 - "Community 27"
Cohesion: 0.15
Nodes (19): Any, Path, Any, Path, _build_loss_function_label(), build_loss_plot_options(), create_initial_loss_placeholder(), _enabled_channel_labels() (+11 more)

### Community 28 - "Community 28"
Cohesion: 0.18
Nodes (8): PyramidPoolingModule, Squeeze-and-Excitation (SE) and Pyramid Pooling Module (PPM) for encoder-decoder, Squeeze-and-Excitation block: channel attention via global pooling and two FC la, Pyramid Pooling Module: multi-scale context via adaptive pooling and concat., SELayer, Tensor, TestPyramidPoolingModule, TestSELayer

### Community 29 - "Community 29"
Cohesion: 0.10
Nodes (14): generate_synthetic_parenthesis_dataset(), Generate synthetic parenthesis dataset for sanity-check training (512x512)., Path, Path, current_session_metadata(), Unit tests for synthetic_parenthesis mode (512-only) and dataset generation., Create a minimal 512x512 5-band source tile and filtered_tiles.json., TestGenerateSyntheticParenthesisDataset (+6 more)

### Community 30 - "Community 30"
Cohesion: 0.11
Nodes (8): Compute Smooth L1 Loss.          Args:             pred: Predicted values, Compute Dice Loss.          Args:             pred: Predicted values, Compute IoU Loss.          Args:             pred: Predicted values, Compute Soft IoU Loss using sigmoid.          Args:             pred: Predicted, Compute Encouragement Loss.          Encourages predictions to be >= threshold w, Compute Focal Loss for regression.          The loss is computed as:         FL, Compute Combined Loss.          Args:             pred: Predicted values, Tensor

### Community 31 - "Community 31"
Cohesion: 0.19
Nodes (5): BinaryFocalBCELoss, Loss functions for training., Initialize Smooth L1 Loss.          Args:             beta: Threshold for smooth, Sigmoid focal loss (Lin et al. 2017) for binary segmentation in [0, 1]., SoftDiceLoss

### Community 32 - "Community 32"
Cohesion: 0.18
Nodes (7): compute_surface_roughness_channel(), Local standard deviation of grayscale intensity — proxy for grain size / surface, Values are raw local_std, not normalized to [0,1] per block., Single image with a smooth half and a noisy half — roughness should be higher in, Two blocks with the same content must produce the same raw values., A uniformly smooth image should NOT have max near 1.0 (old bug: per-block normal, TestComputeSurfaceRoughnessChannel

### Community 33 - "Community 33"
Cohesion: 0.17
Nodes (9): main(), Test the filter_tiles.py script., Test that --features argument is required., Test that --targets argument is required., Test that --output argument is required., Test that script validates directories exist., Test that script calls TileFilter with correct arguments., Test that script handles --min-target-coverage argument. (+1 more)

### Community 34 - "Community 34"
Cohesion: 0.07
Nodes (58): Dataset, Any, device, Figure, LayerRegistry, Module, ndarray, Path (+50 more)

### Community 35 - "Community 35"
Cohesion: 0.29
Nodes (5): Path, backup_named_best_checkpoint(), experiment_checkpoint_name(), TestBackupNamedBestCheckpoint, TestExperimentCheckpointName

### Community 36 - "Community 36"
Cohesion: 0.08
Nodes (16): Update registry with model metrics from a training run.          Args:, Get tile entry by ID., Get all tiles, optionally filtered.          Args:             filter_valid: If, Registry for tile metadata including geographic bounds and metrics., Initialize tile registry.          Args:             registry_path: Path to regi, Get registry metadata., Initialize empty registry structure., Load registry from JSON file. (+8 more)

### Community 37 - "Community 37"
Cohesion: 0.18
Nodes (10): DoubleConv, U-Net architectures for semantic segmentation., Bilinear upsample + 3x3 conv — artifact-free alternative to ConvTranspose2d., Double convolution block: Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> Dropout., Initialize DoubleConv block.          Args:             in_channels: Input chann, Initialize U-Net.          Args:             in_channels: Number of input channe, UpsampleConv, U-Net architecture with SatlasPretrain pretrained encoder. (+2 more)

### Community 38 - "Community 38"
Cohesion: 0.27
Nodes (15): calibrate_thresholds(), classify_illumination(), compute_tile_hsv(), inside_boundary_tile_ids(), load_illumination_from_vector(), load_registry(), main(), normalize_tile_id() (+7 more)

### Community 39 - "Community 39"
Cohesion: 0.19
Nodes (14): build_valid_mask(), extract_boundaries_from_raster(), rasterize_boundaries_to_mask(), Extract valid-data boundary polygons from a raster and write as vector. Used to, Build binary mask: 1 = valid (not white, not nodata), 0 = invalid., Extract boundary polygons for valid-data regions (non-white, optional non-nodata, Write GeoDataFrame to GeoJSON or shapefile., Rasterize boundary vector to binary mask (same shape as reference raster).     1 (+6 more)

### Community 40 - "Community 40"
Cohesion: 0.10
Nodes (52): AblationManifest, AblationRow, AblationManifest, AblationRow, AblationTable, layer_short_name(), load_manifest(), _parse_row() (+44 more)

### Community 41 - "Community 41"
Cohesion: 0.29
Nodes (8): ResolvedTrainingPaths, _add_background_tiles(), prepare_tiles_and_splits(), Training setup: tile loading/splits, dataloaders, model and training components., TrainingComponents, log_training_config_summary(), Resolved training config: paths, layer registry, splits, illumination, normaliza, ResolvedTrainingPaths

### Community 42 - "Community 42"
Cohesion: 0.13
Nodes (13): empty_rgb_tile(), Create a valid RGB tile with data., Create target tile with only background (all zeros)., Create an empty RGB tile (all zeros or nodata)., Test summary printing., Test that summary prints correctly., Create RGB tile with very few valid pixels (< 1%)., Create target tile with lobe pixels (proximity map). (+5 more)

### Community 43 - "Community 43"
Cohesion: 0.35
Nodes (12): aspect_component_from_dem(), aspect_sin_cos_from_dem(), _dem_invalid_mask(), _pixel_sizes(), DEM-based slope magnitude (degrees) and downslope aspect as sin/cos., slope_magnitude_degrees_from_dem(), ndarray, _params() (+4 more)

### Community 44 - "Community 44"
Cohesion: 0.14
Nodes (4): DemAspectSinTransform, DemSlopeMagnitudeTransform, Compute one block. Returns (H, W) float32 array., ndarray

### Community 45 - "Community 45"
Cohesion: 0.33
Nodes (3): Compute in_channels from the layers config and warn if YAML model.in_channels di, validate_in_channels(), TestValidateInChannels

### Community 46 - "Community 46"
Cohesion: 0.23
Nodes (5): _normalize_array_01(), SlopeStripesTransform, Tests for surface roughness (coarseness) channel computation., TestNormalizeArray01, TestSlopeStripesTransformPadding

### Community 48 - "Community 48"
Cohesion: 0.29
Nodes (5): build_extended_train_tiles(), create_data_splits(), _make_tiles(), TestBuildExtendedTrainTiles, TestCreateDataSplits

### Community 49 - "Community 49"
Cohesion: 0.17
Nodes (7): Test RGB tile checking., Test checking a valid RGB tile., Test checking an empty RGB tile., Test checking a sparse RGB tile below threshold., Test checking a sparse RGB tile with very low threshold., Test RGB tile with insufficient bands., TestCheckRGBTile

### Community 50 - "Community 50"
Cohesion: 0.20
Nodes (6): InputAdapter, Get encoder feature dimensions for decoder construction.          Returns list o, Adapts variable-channel input to 3-channel for pretrained encoder.     Supports:, Freeze encoder parameters., Initialize SatlasPretrain U-Net.          Args:             in_channels: Number, Module

### Community 51 - "Community 51"
Cohesion: 0.17
Nodes (13): Helpers for generating tile index shapefile (e.g. resolving background_train_ids, Resolve set of tile_ids used as background_train for train_usage column.     If, resolve_background_train_ids(), Migrate data from filtered_tiles.json to registry format.          Args:, count_tiles_with_content(), main(), Path, Return (n_with_content, n_total). (+5 more)

### Community 52 - "Community 52"
Cohesion: 0.20
Nodes (19): main(), Path, Path, overfit_gap_stop_reason(), test_full_rgb_keeps_the_layer_name(), test_mlflow_params_list_green_when_only_band_1_is_stored(), test_overfit_gap_reason_names_the_threshold(), test_plot_options_list_green_instead_of_rgb() (+11 more)

### Community 53 - "Community 53"
Cohesion: 0.19
Nodes (12): Module, Path, _get_directory_size(), get_intention_suggestion(), MLflow utilities for experiment tracking., Calculate total size of directory in bytes.      Args:         directory: Path t, Save PyTorch model to MLflow and log its size.      Args:         model: PyTorch, Setup MLflow experiment.      Args:         experiment_name: Name of the experim (+4 more)

### Community 54 - "Community 54"
Cohesion: 0.23
Nodes (13): filter_filtered_tiles_by_boundary(), load_boundary_union(), Filter tiles to those intersecting a boundary (e.g. research boundary). Used to, Load vector and return unary_union of geometries (for intersection tests)., Return True if tile bounds intersect the boundary., Return set of tile_ids that have geographic_bounds intersecting the boundary., Get tile bounds from feature GeoTIFFs and return tile_ids intersecting boundary., Write a new filtered_tiles.json containing only tiles that intersect the boundar (+5 more)

### Community 55 - "Community 55"
Cohesion: 0.24
Nodes (6): Compute baseline metrics for a single tile.          Args:             target_va, Filter tile pairs based on RGB and target criteria.          Args:             f, Check if RGB tile has valid data.          Args:             tile_path: Path to, Check if target tile has any positive values (lobes) and compute baseline statis, ndarray, Path

### Community 56 - "Community 56"
Cohesion: 0.33
Nodes (9): Any, Path, apply_best_hyperparameters(), apply_hyperparameters_from_mlflow_run(), parse_param_value(), Training config utilities: hyperparameter application from YAML or MLflow run., Override config with values from best_hyperparameters.yaml (in-place).     Retur, Override config with params from an MLflow run (in-place).     Returns dict for (+1 more)

### Community 57 - "Community 57"
Cohesion: 0.36
Nodes (8): analyze_all_tiles(), analyze_tile_performance(), main(), Path, Tensor, Analyze performance for all tiles and provide summary statistics.      Args:, Main function - example usage., Analyze model performance for a single tile and compare to baseline.      Args

### Community 58 - "Community 58"
Cohesion: 0.36
Nodes (9): _apply_contrast_saturation_rgb(), _load_config(), main(), ndarray, Path, Apply contrast and saturation to RGB (C, H, W), values 0-255. Returns same shape, Rotate features and target by k_rot (0,1,2,3), apply c/s to RGB; write to feat_p, _write_augmented_tile() (+1 more)

### Community 59 - "Community 59"
Cohesion: 0.25
Nodes (14): MosaicPredictor, _apply_normalization_stats(), _deep_merge(), _find_source_raster(), _load_boundary_tiles(), _load_merged_config(), main(), Path (+6 more)

### Community 60 - "Community 60"
Cohesion: 0.29
Nodes (4): FocalLoss, Focal Loss for regression tasks with extreme class imbalance.      Adapted from, Initialize Focal Loss for regression.          Args:             alpha: Weightin, TestFocalLoss

### Community 61 - "Community 61"
Cohesion: 0.33
Nodes (4): Soft IoU Loss using sigmoid for smooth gradients., Initialize Soft IoU Loss.          Args:             threshold: Threshold to con, SoftIoULoss, TestSoftIoULoss

### Community 62 - "Community 62"
Cohesion: 0.25
Nodes (5): Weighted Smooth L1 Loss to handle class imbalance., Initialize Weighted Smooth L1 Loss.          Args:             beta: Threshold f, Compute Weighted Smooth L1 Loss.          Args:             pred: Predicted valu, WeightedSmoothL1Loss, TestWeightedSmoothL1Loss

### Community 63 - "Community 63"
Cohesion: 0.47
Nodes (4): _padded_window(), Expand *core* window by *padding* pixels, clamped to raster bounds.      Retur, TestPaddedWindow, Window

### Community 64 - "Community 64"
Cohesion: 0.31
Nodes (9): make_parenthesis_mask(), place_one_shape(), place_random_parentheses_on_tile(), Shared helpers for drawing synthetic parenthesis shapes on rasters., Burn one shape into rgb (black) and target (target_value inside, keep existing o, Place shapes_per_tile random ( and ) shapes on features (modify first 3 bands to, rotate_mask(), ndarray (+1 more)

### Community 65 - "Community 65"
Cohesion: 0.31
Nodes (8): compute_tile_baselines(), main(), ndarray, Path, Recalculate baseline metrics for all tiles in filtered_tiles.json.      Args:, Compute baseline metrics for a single tile.      Args:         target_values:, Recalculate baseline metrics., recalculate_baselines()

### Community 66 - "Community 66"
Cohesion: 0.47
Nodes (8): _apply_experiment_overrides(), _deep_merge(), _load_base_config(), _load_experiment_overrides(), main(), _print_summary(), Path, _run_single_experiment()

### Community 67 - "Community 67"
Cohesion: 0.60
Nodes (4): main(), _move_layers_from_tiles_raster_if_needed(), Path, Create the full segmentation raster from the synthetic RGB-with-shapes layer (da

### Community 68 - "Community 68"
Cohesion: 0.19
Nodes (13): main(), _pad_channel_dim(), _print_applied_hyperparameters(), Tensor, Return saved tensor sliced to `target_shape` if exactly one dim differs     and, Return saved tensor padded with zeros to `target_shape` if exactly one     dim d, _slice_channel_dim(), Any (+5 more)

### Community 69 - "Community 69"
Cohesion: 0.31
Nodes (4): EncouragementLoss, Loss that encourages model to predict higher values for lobe areas., Initialize Encouragement Loss.          Args:             lobe_threshold: Thresh, TestEncouragementLoss

### Community 70 - "Community 70"
Cohesion: 0.57
Nodes (7): classify_tiles_by_shadow_mask(), load_registry(), load_shadow_union(), main(), Path, write_qgis_layer(), _write_qml()

### Community 71 - "Community 71"
Cohesion: 0.36
Nodes (7): compare_runs(), get_run_data(), Path, Get all parameters and final metrics for a run., Compare two MLflow runs., Read a single value from MLflow param/metric file., read_mlflow_value()

### Community 72 - "Community 72"
Cohesion: 0.22
Nodes (9): Tensor, _apply_color_augmentation(), _apply_geometric_augmentation(), _apply_lobe_augmentation(), _apply_train_augmentation(), _color_params_from_config(), Random photometric augmentation on RGB channels only.      rgb_dropout_prob: pro, TestColorAugmentationRgbOnly (+1 more)

### Community 73 - "Community 73"
Cohesion: 0.48
Nodes (3): BCEWithLabelSmoothing, BCE with optional label smoothing to reduce overfitting to hard 0/1 targets., TestBCEWithLabelSmoothing

### Community 74 - "Community 74"
Cohesion: 0.33
Nodes (4): CombinedLoss, Combined loss: IoU + Weighted Smooth L1 for both segmentation and regression., Initialize Combined Loss.          Args:             iou_weight: Weight for IoU, TestCombinedLoss

### Community 75 - "Community 75"
Cohesion: 0.33
Nodes (4): DiceLoss, Dice Loss for segmentation tasks., Initialize Dice Loss.          Args:             threshold: Threshold to binariz, TestDiceLoss

### Community 76 - "Community 76"
Cohesion: 0.33
Nodes (4): IoULoss, IoU Loss (Jaccard Loss) for segmentation tasks., Initialize IoU Loss.          Args:             threshold: Threshold to binarize, TestIoULoss

### Community 77 - "Community 77"
Cohesion: 0.33
Nodes (3): Merge per-illumination overrides on top of base augmentation config.      Overri, _resolve_per_illumination_config(), TestPerIlluminationOverrides

### Community 78 - "Community 78"
Cohesion: 0.40
Nodes (3): Match spatial dimensions of x to target using interpolation.          Args:, Forward pass.          Args:             x: Input tensor [B, 5, H, W] (RGB + DEM, Tensor

### Community 79 - "Community 79"
Cohesion: 0.60
Nodes (5): _find_combined_dir(), main(), Path, split_combined_tiles(), _split_tile()

### Community 80 - "Community 80"
Cohesion: 0.47
Nodes (5): main(), Path, Update proximity map paths in filtered tiles JSON.      Args:         filtered_t, Update proximity paths in filtered tiles., update_proximity_paths()

### Community 81 - "Community 81"
Cohesion: 0.33
Nodes (4): Test TileFilter initialization., Test default initialization., Test custom initialization., TestTileFilterInitialization

### Community 82 - "Community 82"
Cohesion: 0.33
Nodes (4): Test target tile checking., Test checking target tile with lobe pixels., Test checking target tile with only background., TestCheckTargetTile

### Community 83 - "Community 83"
Cohesion: 0.47
Nodes (5): _ensure_deps(), _format_duration(), notify_training_finished(), Voice notification when training finishes. Uses gTTS and pygame to speak duratio, Speak a short message: training finished, duration (hours and minutes), and epoc

### Community 84 - "Community 84"
Cohesion: 0.48
Nodes (3): ACLLoss, Adaptive Correction Loss (ACL): λ·Dice + (1−λ)·Focal.      Legacy proximity/regr, TestACLLoss

### Community 85 - "Community 85"
Cohesion: 0.13
Nodes (16): analyze_random_baseline_iou(), Random baseline IoU analysis for proximity maps., Calculate what IoU a random predictor would achieve (predict random_fraction of, main(), _find_experiment_runs(), _format_value(), main(), _print_comparison_table() (+8 more)

### Community 93 - "Community 93"
Cohesion: 0.43
Nodes (7): _deep_merge(), _iou_binary(), _load_merged_config(), main(), ndarray, Path, create_training_dataloaders()

### Community 105 - "Community 105"
Cohesion: 0.21
Nodes (14): Any, DataLoader, device, Module, Optimizer, Path, load_training_checkpoint(), Save training checkpoint (model, optimizer, optional scheduler, optional full lo (+6 more)

### Community 106 - "Community 106"
Cohesion: 0.33
Nodes (8): _create_segmentation_in_memory(), create_segmentation_layer(), Create segmentation layer from raster (Felzenszwalb, block processing)., Read raster, run OBIA-style segmentation (Felzenszwalb), write segment ID layer(, _segment_raster_band(), tqdm(), ndarray, Path

### Community 107 - "Community 107"
Cohesion: 0.39
Nodes (6): Path, Path, consume_stop_request(), test_missing_stop_file_does_not_halt(), test_none_models_dir_does_not_halt(), test_stop_file_halts_and_is_removed()

### Community 108 - "Community 108"
Cohesion: 0.32
Nodes (4): get_all_tile_ids_from_dirs(), Return set of tile_id that have both a feature file and a target file., TestGetAllTileIdsFromDirs, TestSaveLoadRoundTrip

### Community 112 - "Community 112"
Cohesion: 0.36
Nodes (7): _compute_selection_score(), Lower is better. composite = w_loss * val_loss - w_iou * val_iou., _update_early_stopping(), test_patience_stop_records_the_cause(), test_compute_selection_score_composite(), test_compute_selection_score_val_loss_mode(), test_early_stopping_resets_on_composite_improvement()

### Community 114 - "Community 114"
Cohesion: 0.50
Nodes (3): DataLoader, LayerRegistry, create_dataloaders()

## Knowledge Gaps
- **52 isolated node(s):** `run_dev_pipeline.sh script`, `run_full_pipeline.sh script`, `run_production_pipeline.sh script`, `run_synthetic_from_raster_pipeline.sh script`, `run_synthetic_parenthesis_pipeline.sh script` (+47 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **16 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `get_project_root()` connect `Community 85` to `Community 2`, `Community 3`, `Community 6`, `Community 7`, `Community 8`, `Community 10`, `Community 12`, `Community 13`, `Community 17`, `Community 18`, `Community 22`, `Community 23`, `Community 24`, `Community 33`, `Community 36`, `Community 38`, `Community 39`, `Community 40`, `Community 51`, `Community 57`, `Community 58`, `Community 59`, `Community 65`, `Community 66`, `Community 67`, `Community 68`, `Community 70`, `Community 80`, `Community 93`?**
  _High betweenness centrality (0.388) - this node is a cross-community bridge._
- **Why does `resolve_path()` connect `Community 7` to `Community 0`, `Community 2`, `Community 3`, `Community 6`, `Community 8`, `Community 10`, `Community 12`, `Community 13`, `Community 18`, `Community 22`, `Community 23`, `Community 29`, `Community 33`, `Community 36`, `Community 38`, `Community 39`, `Community 41`, `Community 51`, `Community 57`, `Community 58`, `Community 59`, `Community 65`, `Community 67`, `Community 68`, `Community 70`, `Community 80`, `Community 85`, `Community 93`?**
  _High betweenness centrality (0.216) - this node is a cross-community bridge._
- **Why does `create_criterion()` connect `Community 19` to `Community 41`, `Community 22`, `Community 23`, `Community 26`, `Community 59`?**
  _High betweenness centrality (0.162) - this node is a cross-community bridge._
- **Are the 58 inferred relationships involving `LayerRegistry` (e.g. with `MosaicPredictor` and `ResolvedTrainingPaths`) actually correct?**
  _`LayerRegistry` has 58 INFERRED edges - model-reasoned connections that need verification._
- **Are the 11 inferred relationships involving `TileRegistry` (e.g. with `Tiler` and `ndarray`) actually correct?**
  _`TileRegistry` has 11 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `train_model_with_config()` (e.g. with `get_representative_tile_ids_for_viz()` and `resolve_representative_tiles()`) actually correct?**
  _`train_model_with_config()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `run_dev_pipeline.sh script`, `run_full_pipeline.sh script`, `run_production_pipeline.sh script` to the rest of the system?**
  _407 weakly-connected nodes found - possible documentation gaps or missing edges._
