# Proposal

## Why

The task is regression, so accuracy (the within-±0.05 count) is a derived,
threshold-dependent view of performance; during training the primary signal is
the mean-squared error, and the current training-curve chart, summary lines, and
best-checkpoint selection lead with accuracy. Separately, every run of the
experiment writes its JSON, history, and figure files flat into one output
directory, so results from repeated runs overwrite or interleave; runs are
unidentifiable on disk.

## What Changes

- Report **MSE** as the primary training/evaluation metric: the per-variant
  training-curve chart plots train/test MSE instead of accuracy, the per-epoch
  summary line leads with MSE, and best-checkpoint selection uses test MSE
  (lower is better). The accuracy metric stays computed and recorded in the
  history and final metrics — it is no longer the headline.
- Give **each experiment run a UUID**: every invocation of the runner creates a
  fresh `results/fuzzy_logic_contrastive/<uuid>/` directory and writes that
  run's per-variant metrics JSON, history JSONL, and figure PNGs there instead
  of into the flat output directory.
- The runner prints the UUID (and result path) so the console output maps to
  the on-disk folder.

## Capabilities

### New Capabilities

*(none)*

### Modified Capabilities

- `fuzzy-logic-contrastive-experiment`: the reported-metrics requirement is
  extended so per-epoch training curves and checkpoint selection are MSE-led
  (accuracy remains recorded), and a new requirement is added for
  per-experiment UUID result directories that hold a run's metrics, history,
  and figures.

## Impact

- `compgen/runners/fuzzy_logic_contrastive/` (`run.py`, `config.py`, `plots.py`,
  `step.py`, `__main__.py`) — metric selection, output layout, and console
  output.
- No changes to the shared training engine, model layer, losses, or tracking
  conventions; MLflow run logging is unchanged.
- `results/` layout changes for this runner only (directory already gitignored).
