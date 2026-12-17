# Proposal

## Why

After running the experiment grid, each invocation leaves only a UUID-named
folder; nothing inside (or outside) it records which configuration produced the
results. Reconstructing the epochs, batch size, lambda, seed, or task from the
per-variant metrics JSON requires reading several files and inferring the rest.
The configuration must be persisted alongside the results for reproducibility
and later comparison across runs.

## What Changes

- Persist the fully resolved experiment configuration as `config.json` inside
  each invocation's UUID result directory, written once at the start of the
  invocation.
- Persist an aggregate `summary.json` in the same directory collecting each
  variant's run name and final metrics, so one file (plus the config) captures
  the whole invocation.

## Capabilities

### New Capabilities

*(none)*

### Modified Capabilities

- `fuzzy-logic-contrastive-experiment`: the per-experiment UUID result
  directory requirement is extended to also persist the resolved configuration
  and an aggregate summary of the invocation's results inside the directory.

## Impact

- `compgen/runners/fuzzy_logic_contrastive/run.py` (and `__main__.py` only if
  output messaging references the new files) — no behavior change to training,
  metrics, or tracking.
- Result-directory contents grow by two files per invocation.
