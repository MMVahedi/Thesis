# Proposal

## Why

The per-variant training-curve figures for the fuzzy-logic contrastive
experiment currently plot only the task loss (train/test MSE) and R². For the
variants trained with a positive contrastive coefficient, the contrastive
component of the objective is invisible in the curves, so there is no visual
way to check whether the contrastive term is decreasing, plateauing, or
oscillating during training — diagnostics that are reported only as final
numbers.

## What Changes

- For model variants whose contrastive coefficient is not zero, the
  per-variant training-curve figure gains a contrastive-loss panel plotting the
  per-epoch mean training contrastive loss recorded in the epoch history
  (`train_metrics["contrastive_loss"]`).
- Variants with a zero contrastive coefficient keep exactly the current
  two-panel figure (MSE and R²) — no empty or zero-valued contrastive panel.
- The figure layout adapts: one row with two panels for baseline variants,
  one row with three panels (or an additional row) for contrastive variants,
  so the existing curves stay the same size and legibility.

## Capabilities

### New Capabilities

- *(none)*

### Modified Capabilities

- `fuzzy-logic-contrastive-experiment`: the training-curves requirement is
  extended so that for variants with a non-zero contrastive coefficient the
  per-epoch training-curve figure also plots the contrastive loss; baseline
  (zero-coefficient) variants are unchanged.

## Impact

- `compgen/runners/fuzzy_logic_contrastive/plots.py` — `plot_training_curves`
  needs the variant's contrastive coefficient (or a flag) and a third panel.
- `compgen/runners/fuzzy_logic_contrastive/run.py` — the call site passes the
  variant's `lambda_contrastive` to the plotting helper.
- No changes to the training engine, losses, model, or dataset layers; the
  per-epoch contrastive loss is already recorded in `train_metrics`.
