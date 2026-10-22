# Article Plan — CNN Mapping of Solifluction Lobes (Qaanaaq, NW Greenland)

**Working title (candidates):**
- *Detecting solifluction lobes from high-resolution aerial imagery with convolutional neural networks: a methodological framework*
- *A CNN-based remote sensing workflow for mapping solifluction lobes in periglacial terrain (Qaanaaq, NW Greenland)*

**Target volume:** comparable to the Gully-ERFNet paper (`docs/external_documents_articles/Gully-ERFNet ...pdf`) — ~18–20 typeset pages, ~8,000–9,000 words, 7–9 figures, 4–6 tables, ~60–80 references.

**Scope:** one self-contained article covering the **full Qaanaaq solifluction-lobe CNN project** — study area, data, methods, training, ablations, map outputs, and geomorphological discussion. This is part of the doctoral dissertation but is **not** split across follow-up papers; later dissertation articles will address different topics.

**Framing (per your promoter):** the contribution is **the methodology and the application/use case**, not a brand-new architecture. We position the novelty as: *first systematic CNN remote-sensing workflow applied to solifluction lobes*, with a transparent, reproducible pipeline (multi-channel input, proximity-map targets, baseline-aware evaluation, ablations). We explicitly do **not** claim a novel network.

---

## 1. Proposed structure (chapter names + contents)

The structure mirrors a methods-heavy remote-sensing paper (like Gully-ERFNet) but is reframed for a geomorphology audience.

### Abstract
- Problem: solifluction lobes are diagnostic periglacial landforms; manual mapping is slow/subjective.
- Approach: CNN semantic-segmentation pipeline on 0.2 m aerial imagery + terrain-derived channels, proximity-map / binary targets.
- Study area: Qaanaaq region, NW Greenland (EPSG:3413; see `configs/project_metadata.yaml`).
- Headline result: best validation IoU, baseline-relative improvement, ablation and permutation-importance takeaways, AOI mosaic.
- Significance: reproducible workflow; first application of CNN remote sensing to solifluction lobes; map product over the research AOI.

### 1. Introduction
- **1.1 Periglacial environments and solifluction.** What periglacial environments are; permafrost/active-layer context; solifluction as slow downslope flow of water-saturated soil; lobes as tongue-shaped/arcuate diagnostic landforms. Why mapping them matters (permafrost degradation, climate-sensitive geomorphology, landscape evolution). Cite the permafrost/ice-wedge polygon mapping review in `docs/external_documents_articles/`.
- **1.2 Why automated mapping.** Limits of field survey and manual visual interpretation (labour, subjectivity) — parallel the Gully-ERFNet motivation but for lobes.
- **1.3 CNNs in remote sensing (brief history).** From pixel-/object-based (PBIA/OBIA) methods to deep learning; U-Net and encoder–decoder segmentation; transfer learning and remote-sensing pretraining (e.g. SatlasPretrain). Note CNN successes on *linear/sparse* landforms (gullies, glaciers, patterned ground) and the **gap**: almost no CNN work on solifluction lobes.
- **1.4 Aim, objectives, contributions.** State explicitly: (i) a complete, reproducible CNN workflow for solifluction-lobe detection; (ii) multi-channel input design (imagery + terrain + texture/segmentation hints); (iii) baseline-aware evaluation, ablations, and channel-importance analysis; (iv) a georeferenced lobe map over the Qaanaaq AOI; (v) honest discussion of what works and what does not. **No claim of a novel architecture.**

### 2. Study area and data
- **2.1 Study area.** Qaanaaq region, NW Greenland; periglacial setting, terrain, why lobes occur here. Maps from `docs/readme_assets/` (location overview + detail). Extent/CRS from `configs/project_metadata.yaml`.
- **2.2 Data sources.** 0.2 m/pixel aerial imagery (RGB); ArcticDEM-derived DEM, slope, and derived geometry channels; spatial reference EPSG:3413. Resolution/extent table.
- **2.3 Reference data (labels).** Manual lobe outlines digitised in QGIS; research boundary (AOI); shadow mask; illumination context. Discuss label subjectivity and how the AOI/boundary constrains training (see `README.md` → Research boundary, Illumination tagging).

### 3. Methods
This is the heart of the paper. Suggested figure: a single **workflow diagram** (data prep → tiling → training → evaluation → inference → mosaic), analogous to Gully-ERFNet Fig. 2.
- **3.1 Pipeline overview.** End-to-end flow; reproducibility (Poetry, configs, MLflow). Reference `docs/cnn_training_plan.md`, `docs/training_how_it_works.md`.
- **3.2 Target representation: proximity maps and binary mode.** Why proximity maps (0–20) instead of hard binary masks; how they encode distance-to-lobe and soften boundaries; binary mode for final models. Reference `src/data_processing/raster_utils.py` (`ProximityMapGenerator`), `docs/model_architecture.md`.
- **3.3 Input channels.** RGB + optional terrain and texture layers: segmentation hint, slope-stripes (Gabor), multiscale surface roughness, slope magnitude, aspect sin/cos. Channel table (from `README.md` → Input layers). Reference `docs/gully_erfnet_multiscale_segmentation.md`, `docs/plan_stripe_channel_data_preparation.md`.
- **3.4 Tiling and dataset construction.** 256/512 tiles with overlap; tile registry; train/val/test split; AOI filtering; illumination tagging (sun/shadow/mixed). Reference `README.md` → Tile registry, `docs/workflow_512_tiles.md`.
- **3.5 Class imbalance and data strategy.** Sparse positives; background-tile inclusion, augmentation (geometric + photometric), weighted illumination sampling. Reference `docs/tile_filtering_guide.md`, `configs/data_preparation_config.yaml`.
- **3.6 Model architecture.** Baseline U-Net and SatlasPretrain-encoder U-Net (ResNet50); multi-channel input adapter; optional SE + PPM (Gully-ERFNet–style). Make clear these are **adopted, not invented**. Reference `docs/model_architecture.md`, `src/models/`.
- **3.7 Loss functions.** BCE+pos_weight, BCE+Dice, focal, ACL (adaptive correction). Reference `docs/loss_functions.md`, `docs/focal_loss_explained.md`.
- **3.8 Training procedure.** Optimizer, LR schedule, early stopping, gradient clipping, warm start. Hyperparameter tuning with Optuna. Hardware note. Reference `docs/training_recommendations.md`, `docs/OPTUNA_QUICK_START.md`.
- **3.9 Evaluation design.** Metrics (IoU, MAE/RMSE, precision/recall/F1); **per-tile baseline** (predict-zero) and improvement over baseline; **permutation importance** for channel ranking (`scripts/perm_importance_per_illumination.py`; latest: `personal/perm_importance_exp28.json`). Training ablations (channels, SE/PPM, loss, illumination, RGB bands). Reference `docs/baseline_preparation_guide.md`, `docs/paper1_ablation_matrix_plan.md`.
- **3.10 Inference, mosaicking, and post-processing.** Tile-wise prediction stitched into a georeferenced GeoTIFF over the AOI; optional morphological cleanup. Reference `scripts/predict_boundary_mosaic.py`, `src/inference/mosaic_predictor.py`.

### 4. Results
- **4.1 Best configuration.** Headline metrics + best-tile prediction figure (`docs/readme_assets/current_best_prediction.png`). Current best: exp_28 stack (11 channels, SE+PPM, ACL v2).
- **4.2 Channel ablation (training).** Controlled runs: full stack vs minus-one-channel variants; RGB band ablations (G-only, R+B, etc.) informed by permutation importance.
- **4.3 Permutation importance.** Table/figure from exp_28: Green dominates RGB; slope magnitude is the strongest auxiliary channel; roughness scales and stripes near-zero. Compare briefly to exp_22 for consistency.
- **4.4 Architecture / module ablation.** Baseline vs +SE vs +PPM vs +both; SatlasPretrain U-Net vs plain U-Net.
- **4.5 Loss-function comparison.** BCE vs BCE+Dice vs ACL.
- **4.6 Illumination / data ablations.** Sun-only vs sun+shadow; augmentation; background tiles.
- **4.7 Comparison baselines.** Random Forest (per-pixel features) and at least one alternative CNN variant.
- **4.8 Map product and qualitative assessment.** AOI mosaic (`data/predictions/boundary_mosaic_exp26.tif` or latest); overlay with manual outlines in QGIS; good tiles vs failure cases (`representative_tile_6953`); map-level metrics if available.
- Tables analogous to Gully-ERFNet Tables 2–6 (ablation, comparison, metrics).

### 5. Discussion
- **5.1 Methodological insights.** Applying CNNs to subtle, low-contrast periglacial landforms; value of proximity targets and baseline-aware evaluation. Reference `docs/no_learning_improvement_causes.md`, `docs/training_plateau_analysis.md`.
- **5.2 Which inputs matter.** Synthesise ablation + permutation importance: Green band, slope magnitude, diminishing returns from roughness/stripes; implications for simpler pipelines.
- **5.3 Geomorphological relevance.** What the Qaanaaq lobe map shows about solifluction patterning in the AOI; relation to terrain, illumination, and periglacial context; limits of spectral-only vs multi-channel cues.
- **5.4 Limitations.** Single site, label subjectivity, performance ceiling, class imbalance, shadow, incomplete lobes at tile edges.
- **5.5 Future work (within broader research programme).** Multi-temporal change, transfer to other Arctic sites, fusion with field data — noted as directions beyond this paper, not as planned sequels to it.

### 6. Conclusions
- Reproducible CNN workflow for solifluction lobes; key ablation and channel-importance findings; Qaanaaq map demonstration; outlook for periglacial remote sensing.

### Back matter
- Data & code availability (repo, configs, MLflow), author contributions, funding, acknowledgements, references.

---

## 2. Suggested figures and tables

**Figures:** (1) study-area location maps; (2) example lobes + labels; (3) workflow diagram; (4) input-channel panel; (5) architecture diagram (U-Net + SE/PPM); (6) training curves + baseline comparison; (7) permutation-importance bar chart; (8) qualitative predictions (good + failure); (9) AOI mosaic with outline overlay.

**Tables:** (1) data sources & resolutions; (2) final model configuration; (3) channel ablation; (4) permutation importance (IoU drop); (5) module ablation (SE/PPM); (6) loss comparison; (7) model comparison (CNN vs RF); (8) final metrics vs baseline.

---

## 3. Project work still needed for publication

Ranked by impact. Status as of 2026-06.

| Priority | Item | Status |
|----------|------|--------|
| High | Reproducible ablation matrix + table exporter | Phase 1 done — [paper1_ablation_matrix_plan.md](paper1_ablation_matrix_plan.md); Phase 2 (run driver) + `paper1_*` training configs pending |
| High | Controlled training ablations (channel, RGB band, module, loss) | Planned — see manifest |
| High | Random Forest comparison baseline | Backlog **#23** |
| High | AOI-level map metrics (mosaic vs manual outlines) | Not started |
| Medium | Post-processing (morphological cleanup) + before/after metrics | Backlog **#20** |
| Medium | Figure-generation scripts | Not started |
| Medium | Frozen paper experiment configs + seeds | Not started |
| Low–medium | Label subjectivity quantification | Not started |

Permutation importance on current best model: **done** — `personal/perm_importance_exp28.json`.

---

## 4. References to gather (starter list)

- **Periglacial / solifluction:** Matsuoka (solifluction processes & rates); Ballantyne *Periglacial Geomorphology*; French *The Periglacial Environment*; recent Arctic permafrost-landform mapping (incl. the ice-wedge-polygon review in `docs/external_documents_articles/`).
- **CNN remote sensing / segmentation:** Ronneberger et al. 2015 (U-Net); Chen et al. 2018 (DeepLabV3+); Hu et al. 2018 (SE); Zhao et al. 2017 (PPM/PSPNet); Romera et al. 2018 (ERFNet); SatlasPretrain (Bastani et al.).
- **Analogous landform CNN work:** Gully-ERFNet (Li et al. 2025, the reference paper); CNN mapping of patterned ground, thermokarst, ice-wedge polygons, glacial landforms.

---

## 5. Open questions

- **Target journal?** (*Geomorphology*, *Permafrost and Periglacial Processes*, *Earth Surface Processes and Landforms*, or *International Journal of Digital Earth* like the reference.) This sets length and emphasis.
- **Classical RF baseline?** Recommended for reviewer expectations; you prefer RF — backlog **#23**.
- **Second sub-area within Qaanaaq?** Optional; would strengthen robustness claims but not required if the single AOI map is the product.
- **Map-level metrics?** Worth adding before submission — geomorphology reviewers expect mosaic-level accuracy, not only per-tile IoU.

---

*Cross-references:* `README.md`, `docs/project_features.md`, `docs/model_architecture.md`, `docs/cnn_training_plan.md`, `docs/loss_functions.md`, `docs/baseline_preparation_guide.md`, `docs/workflow_512_tiles.md`, `docs/gully_erfnet_multiscale_segmentation.md`, `docs/paper1_ablation_matrix_plan.md`, `configs/project_metadata.yaml`, `configs/experiments/paper1_ablation_manifest.yaml`, `personal/perm_importance_exp28.json`.
