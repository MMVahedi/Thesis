# Design

## Context

The runner already records per-epoch evaluation (named `train`/`test` eval sets
through `compgen.training.fit`), writes per-variant metrics JSON + history
JSONL + curve PNGs, and selects the best checkpoint by `test_accuracy`
(higher-is-better). Output files go flat into `config.output_dir`. See
proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- MSE-led training narrative: curve panels, summary lines, and checkpoint
  selection all key off test/train MSE.
- One UUID-named directory per experiment invocation holding all of that
  invocation's artifacts, with the UUID surfaced in the console output.

**Non-Goals:**
- Removing the accuracy metric from history or final metrics (it stays
  recorded, just not primary).
- Changing the shared training engine, tracking layer, or any other runner.
- Renaming/ migrating existing flat output files; old results stay where they
  are.

## Decisions

- **MSE everywhere by changing the runner, not the engine.** `fit` is
  task-agnostic and agnostic to which metric is "primary"; it already accepts
  `metric_for_best` and `higher_is_better`. So the change is: runner passes
  `metric_for_best="test_mse"`, `higher_is_better=False`; the eval step already
  emits `mse`; `plots.py` swaps the accuracy panel for an MSE panel (loss panel
  and MSE panel are numerically identical here — the task loss *is* MSE — so
  the figure becomes loss/MSE on the left and a **log-scale MSE** panel or
  accuracy as a secondary panel? Decision: keep a two-panel layout but make the
  right panel **test/train MSE on a log scale** only if the left panel becomes
  something else — simplest coherent choice: left panel train/test MSE (linear),
  right panel train/test **R²**, which is regression-native and already
  recorded per split; accuracy remains in JSONL only.)
  - Rationale: a chart with two panels showing the same numbers is wasted
    space; R² is the reference's other headline regression metric.
  - Alternative considered: keep accuracy as the second panel — rejected per
    the request to report MSE instead.
- **Summary lines report test MSE** (from the epoch's eval metrics) instead of
  accuracy; the shared `fit` verbose printer already prints all eval metric
  keys generically, so no engine change is needed — only the eval step's
  metric set stays, and the `best` marker semantics follow
  `metric_for_best` automatically (it reflects `record.improved`).
- **UUID per invocation, not per variant.** `run_experiment` generates
  `uuid.uuid4().hex` once, creates `<output_dir>/<uuid>/`, and passes that
  directory to every `run_variant`. Per-variant file names are unchanged.
  - Alternative: UUID per variant — rejected; the four variants of one
    invocation belong together for comparison.
- **Console mapping.** `main()` prints the run directory at start and the
  per-variant summary lines at the end already identify each variant; add the
  UUID/directory to the final "Wrote N result records" line.
- **No config flag for the UUID.** The directory is always UUID-named; the
  parent `output_dir` remains configurable. A `--output-dir -` style escape
  hatch is out of scope.

## Risks / Trade-offs

- [Best-checkpoint semantics flip from accuracy to MSE] → Both are recorded in
  history; comparisons with previously saved runs must note the change. The
  `improved` flag meaning changes accordingly.
- [Old flat-layout results become hard to mix with new runs] → New runs nest
  under their own UUID directory; the parent directory still accumulates
  run-level folders, so nothing is overwritten.
- [R² per epoch adds a small eval cost] → It is computed from errors already
  produced by the eval step; no extra forward passes.

## Open Questions

*(none)*
