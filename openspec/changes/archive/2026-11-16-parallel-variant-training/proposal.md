# Proposal

## Why

The fuzzy-logic models are tiny (151k parameters) and do not come close to
filling the GPU's VRAM or its compute, yet one invocation trains its four
variants strictly one after another — so grid runs like the current
200-epoch sweeps idle the GPU most of the time. Training the variants of one
invocation concurrently would cut wall-clock time roughly by the parallelism
factor without changing any result.

## What Changes

- Add a parallelism setting to the experiment: a maximum number of variants
  trained simultaneously (default 1 = today's sequential behavior), exposed as
  configuration and a CLI flag.
- When the setting is above 1, the runner spawns one worker process per
  variant (up to the limit) and trains variants concurrently; each worker
  handles everything for its variant — training, evaluation, and writing its
  own per-variant artifacts into the invocation's result directory.
- The invocation's shared artifacts (config, summary, console mapping) remain
  the parent's responsibility; per-epoch progress in workers is emitted as
  variant-prefixed summary lines instead of per-batch bars, which would
  interleave unreadably.
- Results stay deterministic: each worker seeds exactly as the sequential path
  does, so a variant's metrics do not depend on scheduling order.

## Capabilities

### New Capabilities

*(none)*

### Modified Capabilities

- `fuzzy-logic-contrastive-experiment`: the four-model comparison and
  run-artifact requirements are extended so variants may train concurrently
  under a configurable parallelism limit, with unchanged metrics, artifacts,
  and per-variant determinism.

## Impact

- `compgen/runners/fuzzy_logic_contrastive/` — `config.py` (new setting),
  `run.py` (worker orchestration via `multiprocessing` spawn), `__main__.py`
  (flag). `run_variant` becomes worker-safe.
- The shared training engine, model layer, losses, and tracking layer are
  untouched; each worker logs its own MLflow run as today.
- CUDA note: with process-based parallelism on Linux, the spawn start method
  is required (fork + CUDA is unsafe); the parent must not initialize CUDA
  before spawning.
