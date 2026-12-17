# Tasks

## 1. Configuration

- [x] 1.1 Add `max_parallel_variants: int = 1` to `ExperimentConfig` with `__post_init__` validation (must be >= 1) and a `--parallel` CLI flag in `__main__.py`; verify a smoke run's `config.json` records the field and `--parallel 0` is rejected.

## 2. Concurrent orchestration

- [x] 2.1 In `run.py`, refactor `run_variant` to return its metrics without parent-side assumptions (it already writes its own artifacts) and add a worker entry point that runs one variant and ships the metrics back; verify the worker path produces identical per-variant JSON/JSONL/PNG output to the sequential path on a smoke run.
- [x] 2.2 Implement concurrent dispatch in `run_experiment`: when the limit is 1 keep the current sequential loop; otherwise spawn workers with the spawn start method (parent must not initialize CUDA first), collect metrics in variant order, and write `summary.json` as before; verify a `--parallel 2` smoke run produces the same summary structure as a sequential run.
- [x] 2.3 Prefix worker per-epoch summary lines with the variant run name and disable per-batch bars in workers; verify interleaved output from a parallel run remains attributable per variant.

## 3. Determinism and integration

- [x] 3.1 Verify determinism: train one variant sequentially and the same variant under `--parallel 4` with the same seed, and confirm the final metrics JSON files are identical.
- [x] 3.2 Integration run: full default experiment with `--parallel 4 --epochs 3` and confirm four variants complete, artifacts land in the UUID directory (config, summary, 4x JSON/JSONL/PNG), MLflow runs are recorded, and wall-clock time improves over the sequential equivalent.
