---
name: improvements-backlog
description: Manage the project improvements backlog — add new ideas, set priorities, mark items done, re-prioritize after experiments. Use when discussing future improvements, after experiment results, when the user says "add to backlog", or when updating item status.
---

# Improvements Backlog

## Location

`personal/docs/improvements_backlog_v2.md`

Referenced by `.cursor/rules/project-tracking.mdc` (which says *when* to update; this skill says *how*).

## Structure

The backlog has these sections in order:

1. **Where we are** — current best result, running experiments, architecture summary.
2. **What experiments taught us** — numbered lessons learned from past runs.
3. **Priorities** — items grouped into tiers (see below).
4. **Quick reference: experiment-to-action map** — decision tables for interpreting results.
5. **Items from v1 — status** — migration table from the old backlog.

## Tiers

| Tier | Purpose | When to place here |
|------|---------|--------------------|
| 1 | Clean baseline and data | Blocking other work; do first |
| 2 | Data engineering | Biggest leverage; channels, tiles, preprocessing |
| 3 | Training strategy | LR schedules, augmentation, freeze/unfreeze |
| 4 | Loss function experiments | Only after Tier 1-3 baseline is solid |
| 5 | Architecture | Low priority; model is not the bottleneck |
| 6 | Inference and deployment | Not about model quality |

## Item format

Every item follows this template:

```
**N. Short title**
- Why: One sentence on motivation.
- What: Concrete steps.
- Effort: Low / Medium / High.
- Context: (optional) Link to diary entry or chat discussion.
- Status: (only when done/cancelled) Done (exp_XX, YYYY-MM-DD) or Cancelled (reason).
```

Items use **bold numbered headings** (`**5.**`). Sub-items use a letter suffix (`**5b.**`).

## Adding a new item

1. Read the current backlog to find the right tier and the next available number.
2. Pick the tier based on what the item is (data? training? loss? architecture?).
3. Assign the next sequential number globally (not per-tier). If inserting between items, use a letter suffix (e.g. `8b`) to avoid renumbering.
4. Fill in Why / What / Effort.
5. Add a Context line if the idea came from a specific experiment, diary entry, or chat discussion. Use diary paths (`personal/docs/daily_diary/YYYY-MM-DD.md`) or agent transcript references.

## Marking an item done

Do **not** delete completed items — they serve as historical record.

Add a `- Status:` line at the end of the item:

```
- Status: Done (exp_07, 2026-04-10). Background tiles reduced FP rate by 12%.
```

Include: which experiment implemented it, date, and a one-line result summary.

## Cancelling an item

Same approach — add a Status line with the reason:

```
- Status: Cancelled. Superseded by #5 (multi-scale roughness replaces single-scale ablation).
```

## Re-prioritizing

When experiment results change priorities:

1. Move the item text to the new tier section.
2. Keep the original number (do not renumber).
3. Add a note explaining the move: `Moved from Tier 3 to Tier 2 after exp_07 showed data is the bottleneck.`
4. Update **"Where we are"** if the best result or running experiment changed.
5. Update **"What experiments taught us"** with new lessons.
6. Update the **experiment-to-action map** if new decision points emerged.

## When to update the backlog

- After a significant experiment completes (update "Where we are", mark items done, add lessons).
- During design discussions that produce new ideas (add items).
- When the user says "add to backlog" or similar.
- Do **not** update for routine runs that confirm existing knowledge.
