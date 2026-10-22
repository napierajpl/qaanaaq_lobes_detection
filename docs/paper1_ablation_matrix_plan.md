# Paper 1 — Ablation Matrix: Implementation Plan

**Status:** planning (2026-06-24)
**Phase 1:** done (2026-06-24) — export-only pipeline
**Backlog:** `personal/docs/improvements_backlog_v2.md` → **#22** (Phase 1 done; Phase 2 pending), **#23** (RF baseline, next)
**Article context:** [article_1_methodology_plan.md](article_1_methodology_plan.md) §4

---

## 1. Goal

One reproducible workflow that:

1. **Defines** which experiments belong to which paper table (channel ablation, SE/PPM ablation, loss ablation, illumination ablation).
2. **Runs** selected groups (optional — reuse existing MLflow runs when possible).
3. **Exports** paper-ready tables: **CSV** (source of truth), **Markdown**, **LaTeX**.

Separate **run** from **export** so you can regenerate tables after training without re-running GPU jobs.

---



## 2. What already exists


| Piece                         | Location                                                       | Gap                                                     |
| ----------------------------- | -------------------------------------------------------------- | ------------------------------------------------------- |
| Experiment overrides          | `configs/experiments/exp_*.yaml`                               | Not grouped by paper table; no `paper1_*` naming yet    |
| Sequential runner             | `scripts/run_experiment_sequence.py`                           | Runs YAMLs; summary is console-only; no table export    |
| MLflow comparison             | `scripts/compare_experiments.py`                               | Console table; fixed metric/param columns; no CSV/LaTeX |
| Final metrics in MLflow       | `best_val_loss`, `best_val_mae`, `best_val_iou`, `final_epoch` | Logged in `post_training.py`                            |
| Full config in MLflow         | Flattened params from `log_training_config()`                  | Rich enough for layer/loss/arch columns                 |
| Experiment comparison by name | `--runs` / `--prefix` in `compare_experiments.py`              | Need manifest-driven row order and grouping             |


---



## 3. Design



### 3.1 Ablation manifest (single source of truth)

**File:** `configs/experiments/paper1_ablation_manifest.yaml`

```yaml
version: 1
experiment_name: lobe_detection          # MLflow experiment
output_dir: data/paper1_results

tables:
  channel_ablation:
    caption: "Effect of input channels on validation IoU"
    columns: [run_label, channels, best_val_iou, best_val_loss, best_val_mae, mlflow_run_id]
    rows:
      - run_name: exp_01_baseline
        run_label: "RGB + seg"
        experiment_yaml: exp_01_baseline.yaml
      - run_name: exp_17_slope_geometry_full
        run_label: "+ slope geom"
        experiment_yaml: exp_17_slope_geometry_full.yaml
      # ...

  module_ablation:
    caption: "SE and PPM module ablation"
    rows:
      - run_name: exp_17_slope_geometry_full
        run_label: "Baseline"
      - run_name: exp_16_se_ppm
        run_label: "+ SE + PPM"

  loss_ablation:
    rows: [...]

  illumination_ablation:
    rows: [...]

  model_comparison:
    caption: "CNN variants and classical baseline"
    rows:
      - run_name: exp_01_baseline
        run_label: "SatlasPretrain U-Net"
      - run_name: paper1_unet_baseline
        run_label: "U-Net (scratch)"
      - run_name: paper1_rf_baseline
        run_label: "Random Forest"
        source: rf_baseline   # not MLflow — see §3.4
```

**Row resolution order:**

1. If `mlflow_run_id` is set → use that run (pinned reproduction).
2. Else if `run_name` → latest **FINISHED** run with that name in the experiment.
3. Else if `experiment_yaml` only → warn “not run yet”.

Optional per-row: `skip_run: true` (export-only row).

### 3.2 New modules (under `src/analysis/`)

Keep scripts thin; put logic in testable modules.

```
src/analysis/
  ablation_manifest.py    # load/validate manifest YAML
  mlflow_run_lookup.py    # find runs by name/id; extract metrics + params
  table_builder.py        # build pandas DataFrame per table group
  table_export.py         # write CSV, markdown, LaTeX
```

**Why pandas:** already a project dependency; easy CSV + string formatting for LaTeX.

### 3.3 Scripts


| Script                              | Role                                                                                                                                                                                                                      |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/run_ablation_matrix.py`    | `--manifest`, `--tables channel_ablation module_ablation`, `--dry-run`, `--export-after`. Calls `_run_single_experiment` from `run_experiment_sequence.py` for each row that has `experiment_yaml` and is not `skip_run`. |
| `scripts/export_ablation_tables.py` | `--manifest`, `--tables all`, `--output-dir`. No training. Writes `data/paper1_results/{table}.csv`, `.md`, `.tex`.                                                                                                       |


**CLI examples (target):**

```bash
# Plan only
poetry run python scripts/run_ablation_matrix.py --dry-run

# Run one ablation group, then export
poetry run python scripts/run_ablation_matrix.py --tables module_ablation --export-after

# Regenerate tables from existing MLflow runs
poetry run python scripts/export_ablation_tables.py --tables all
```



### 3.4 RF baseline hook (for table #23, later)

Manifest row with `source: rf_baseline` reads metrics from a JSON file produced by a future `scripts/train_rf_baseline.py`:

`data/paper1_results/rf_baseline_metrics.json`

Same schema as MLflow row: `best_val_iou`, `best_val_loss`, `precision`, `recall`, `f1`, etc. The exporter treats RF like any other row — no special-case UI, only a different loader.

---



## 4. Table columns (paper-facing)



### Metrics (from MLflow)


| Key             | Paper use                              |
| --------------- | -------------------------------------- |
| `best_val_iou`  | Primary metric (like Gully-ERFNet IoU) |
| `best_val_loss` | Training objective                     |
| `best_val_mae`  | Regression/proximity quality           |
| `final_epoch`   | Convergence note                       |


**Phase 2 (optional):** precision, recall, F1, Kappa on val set — requires logging these in `post_training.py` or a one-off eval script. Not blocking v1 of exporter.

### Derived display columns (from MLflow params)


| Display      | Source param(s)                                            |
| ------------ | ---------------------------------------------------------- |
| Channels     | `layers.*.enabled` → compact string e.g. `RGB+seg+stripes` |
| Architecture | `model.architecture`, `model.encoder_name`                 |
| SE / PPM     | `model.use_se`, `model.use_ppm`                            |
| Loss         | `training.loss_function`, `training.bce_pos_weight`        |
| Illumination | `data.illumination_filter`                                 |
| Augmentation | `data.augmentation`                                        |


Helper: `src/analysis/mlflow_run_lookup.py` → `summarize_channels(params) -> str`.

### LaTeX output

- `booktabs`-friendly: `\begin{tabular}{lrrrr}` with `\toprule`, `\midrule`, `\bottomrule`.
- Bold best IoU per table (optional flag `--highlight-best`).
- Caption + label from manifest: `\caption{...}`, `\label{tab:channel_ablation}`.

---



## 5. Experiment YAMLs to add (`paper1_*`)

Start with **wrappers** that pin settings for the paper, not duplicate all overrides:


| File                           | Purpose            | Based on                          |
| ------------------------------ | ------------------ | --------------------------------- |
| `paper1_channel_rgb_only.yaml` | RGB only           | strip layers from baseline        |
| `paper1_channel_full.yaml`     | Current best stack | exp_26 / exp_17 pattern           |
| `paper1_module_baseline.yaml`  | No SE/PPM          | `use_se: false`, `use_ppm: false` |
| `paper1_module_se_ppm.yaml`    | + SE + PPM         | exp_16                            |
| `paper1_loss_bce.yaml`         | BCE                | exp_03                            |
| `paper1_loss_acl.yaml`         | ACL                | exp_27/28                         |
| `paper1_illum_sun.yaml`        | Sun only           | exp_01                            |
| `paper1_illum_all.yaml`        | Sun + shadow       | exp_00                            |
| `paper1_unet_scratch.yaml`     | Plain U-Net        | `model.architecture: unet`        |


Each file must set:

```yaml
experiment_name: "paper1_module_baseline"
run_intention: "Paper 1 Table: module ablation — baseline"
# fixed seed when we add global seed support:
training:
  seed: 42
```

**Note:** Check whether `training.seed` is already wired in dataloader/splits; if not, add in Phase 1b (small change in `create_data_splits` + torch/numpy seed).

---



## 6. Implementation phases



### Phase 1 — Export only (today’s focus)

**Deliverables:**

1. `configs/experiments/paper1_ablation_manifest.yaml` — populate from **existing** `exp_`* run names (mapping table below).
2. `src/analysis/` modules (manifest, lookup, builder, export).
3. `scripts/export_ablation_tables.py` — working CSV + markdown + LaTeX.
4. Unit tests: manifest load, param summarizer, markdown/LaTeX snapshot (no MLflow in CI — mock run dicts).

**Acceptance:** Running export against current `mlruns/` produces tables under `data/paper1_results/` even if some rows show “missing run”.

### Phase 2 — Run driver

1. `scripts/run_ablation_matrix.py` wrapping `run_experiment_sequence._run_single_experiment`.
2. `--dry-run`, `--tables`, `--export-after`.
3. Pin `mlflow_run_id` back into manifest after successful runs (optional `--update-manifest`).



### Phase 3 — Paper experiment YAMLs + seeds

1. Add `paper1_*.yaml` configs.
2. Wire `training.seed` if missing.
3. Re-run ablation groups; pin run IDs in manifest.



### Phase 4 — RF baseline (#23)

1. `scripts/train_rf_baseline.py` + `src/analysis/rf_baseline.py`.
2. Manifest `source: rf_baseline` loader in exporter.
3. Row in `model_comparison` table.

---



## 7. Initial manifest mapping (existing experiments)

Use these as **starting rows**; adjust after you confirm which runs are the canonical “paper” configs.


| Table                     | Suggested runs                                                                  | Notes                                |
| ------------------------- | ------------------------------------------------------------------------------- | ------------------------------------ |
| **channel_ablation**      | exp_01 (RGB+seg), exp_06 (+roughness), exp_17 (+slope geom), exp_26 (full 11ch) | One row per channel increment        |
| **module_ablation**       | exp_17 (no SE/PPM), exp_16 (+SE+PPM)                                            | Same init checkpoint story as exp_16 |
| **loss_ablation**         | exp_01 (BCE), exp_14 (bce+dice), exp_27/28 (ACL)                                |                                      |
| **illumination_ablation** | exp_01 (sun), exp_00 (all), exp_21/22 (shadow flags)                            | Pick clearest pair                   |
| **model_comparison**      | exp_01 (SatlasPretrain), TBD U-Net, TBD RF                                      | RF in Phase 4                        |


---



## 8. Tests

```
tests/unit/analysis/
  test_ablation_manifest.py
  test_table_export.py
  test_channel_summary.py
```

- Manifest validation: duplicate `run_name`, missing `experiment_yaml` when `run_name` absent.
- Export: golden-file comparison for a fixed mock DataFrame → `.md` / `.tex` strings.
- No GPU, no MLflow file store in unit tests.

---



## 9. Files to create (Phase 1 checklist)

- [x] `configs/experiments/paper1_ablation_manifest.yaml`
- [x] `src/analysis/__init__.py`
- [x] `src/analysis/ablation_manifest.py`
- [x] `src/analysis/mlflow_run_lookup.py`
- [x] `src/analysis/table_builder.py`
- [x] `src/analysis/table_export.py`
- [x] `scripts/export_ablation_tables.py`
- [x] `tests/unit/analysis/test_ablation_export.py`
- [ ] `data/paper1_results/.gitkeep` (not needed — `data/` is gitignored; outputs written at export time)

Phase 2 adds `scripts/run_ablation_matrix.py`.

---



## 10. Open decisions (confirm before Phase 3 runs)

1. **Canonical “best” config for paper** — exp_26 vs exp_17 vs exp_28? Manifest should reference the one you will cite in text.
2. **Val vs test split** — export val metrics (current) or add held-out test eval script for final table?
3. **Highlight best row** — per table on IoU only, or also loss?
4. **Git-track exports** — commit `data/paper1_results/*.csv` or keep gitignored and regenerate from MLflow?

---



## 11. Relation to #23 (Random Forest)

RF baseline is **not** part of Phase 1. Phase 1 only needs:

- A `model_comparison` table group in the manifest.
- Exporter support for `source: rf_baseline` (stub loader returning empty until JSON exists).

Implement RF after export pipeline is validated on existing CNN runs.

---

*Next step:* implement **Phase 1** (export-only pipeline + manifest populated with existing `exp_`* names).
