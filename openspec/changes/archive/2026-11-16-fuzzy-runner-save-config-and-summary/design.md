# Design

## Context

`run_experiment` already creates `<output_dir>/<uuid>/`, passes it to each
`run_variant`, and prints the directory. The config dataclass (`ExperimentConfig`)
has `__post_init__`-derived fields (`qk_head_dim`, `v_head_dim`, `ffn_dim`) that
must appear resolved, not as `None`.

## Goals / Non-Goals

**Goals:**
- `config.json` — every field of the resolved config, written at invocation
  start (before training) so a crashed run still leaves its config.
- `summary.json` — one file listing each variant's run name and final metrics,
  written after all variants finish.

**Non-Goals:**
- Changing what goes into per-variant metrics JSON or MLflow.
- Backfilling configs for previously produced result directories.
- A global index of runs across invocations.

## Decisions

- **Serialize the dataclass with resolved values.** Use `dataclasses.asdict`
  on the config after `__post_init__` has filled derived fields, with the
  `task_spec` dict included, written via `json.dump(sort_keys=True, indent=2)`.
  - Alternative: `dataclasses.asdict` before derivation — rejected; the point
    is to record what actually ran.
- **Summary is a list, not a dict keyed by run name**, preserving variant
  order: `[{"run_name": ..., ...metrics}, ...]` — the same records `main()`
  already receives, written once by `run_experiment` after the loop.
- **Writing stays in the runner** (experiment-local concern), not the tracking
  layer; MLflow params already carry the key fields for tracked runs.
- **No new config flags** for either file — they are always written. The
  `save_history`/`plot` switches stay per-variant concerns.

## Risks / Trade-offs

- [Two extra small files per invocation] → Negligible size; both live in the
  gitignored results tree.
- [Config fields added later must stay JSON-serializable] → The writer should
  fail loudly (raise) rather than silently drop fields, so a non-serializable
  field is caught in development.

## Open Questions

*(none)*
