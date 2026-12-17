# Design

## Context

The experiment runner (`compgen/runners/fuzzy_logic_contrastive/`) already
records everything needed: `make_step_fn` (step.py) returns
`contrastive_loss` in its per-step metrics, `compgen.training.fit` averages
those into each `EpochRecord.train_metrics`, and `run.py` calls
`plot_training_curves(result.history, run_name)` for each variant when
`config.plot` is on. The plotting helper (plots.py) currently hard-codes a
1×2 panel figure (task MSE, R²) from `eval_metrics`. The variant's
`lambda_contrastive` is available at the call site but not passed to the
plotter. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- Show the per-epoch mean training contrastive loss in the per-variant
  training-curve figure, only for variants with a non-zero contrastive
  coefficient.
- Keep the figure size and the existing MSE/R² panels unchanged.

**Non-Goals:**
- No per-epoch evaluation-side contrastive curve: the training-loop eval step
  deliberately excludes the contrastive term (step.py `make_eval_step_fn`) to
  keep eval losses comparable across variants; changing that is out of scope.
- No changes to the training engine, losses, or metrics recording.
- No new CLI flags; the panel appears automatically based on the variant.

## Decisions

- **Pass the variant's `lambda_contrastive` into `plot_training_curves`**
  (new keyword argument, e.g. `lambda_contrastive: float = 0.0`), rather than
  sniffing the history for a nonzero contrastive series. The coefficient is
  the ground truth for whether the term is active, whereas the recorded series
  is already zero-valued for baseline variants and would invite plotting a
  meaningless zero line. Alternative considered: always plot the panel and let
  it show zeros — rejected as cluttering the baseline figures.

- **Use `record.train_metrics["contrastive_loss"]` as the curve source**,
  i.e. the epoch-mean training contrastive loss already in the history. The
  series is extracted with a helper tolerant of missing keys (records without
  train metrics, or older histories), consistent with the existing
  `_series`-style filtering.

- **Layout: 1×3 panels for contrastive variants, 1×2 for baselines**, with
  `figsize` scaled in width (`(15, 4)` vs `(10, 4)`) so panel sizes stay
  comparable. Alternative considered: a second row — rejected; a single row
  keeps the figure compact and all three curves are per-epoch on the same
  x-axis. Panel order: MSE, contrastive loss, R², so the contrastive panel
  sits between the two loss-derived panels.

- **Only `plots.py` and the `run.py` call site change.** The data already
  exists in the history; no training-loop or tracking changes.

## Risks / Trade-offs

- [Single-epoch default runs have a one-point curve] → Acceptable: a single
  point is plotted as a marker-like dot and the run still completes; the
  panel is informative from two epochs on.
- [Histories from older runs lack a nonzero `contrastive_loss` key] → The
  extraction helper skips records missing the key; if the whole series is
  missing, the panel is drawn empty rather than raising.
- [Figure width grows for contrastive variants] → Kept modest (15 in wide,
  150 dpi); logged to MLflow like before.

## Migration Plan

None — plotting-only change, backward compatible: baseline figures are
byte-identical in structure to today's.

## Open Questions

None.
