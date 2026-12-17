# Design

## Context

The runner trains variants sequentially (`run_experiment` loops
`run_variant`). Models are ~151k parameters; a single run leaves the RTX 2060
mostly idle, and grids are run as sequential invocations. The user asked for
worker processes; this design adopts that with specifics. See proposal.md.

## Goals / Non-Goals

**Goals:**
- Wall-clock speedup proportional to the parallelism limit (up to 4 variants).
- Bit-identical per-variant results whether trained sequentially or
  concurrently, for the same seed.
- Default behavior unchanged (limit = 1).

**Non-Goals:**
- Parallelizing *invocations* (shell loops already do that) or batches/epochs
  within a variant.
- Multi-node or distributed training.
- Making the shared `compgen.training.fit` concurrent — parallelism is
  runner-level orchestration only.

## Decisions

- **Worker processes, not threads.** The tiny float64 models spend a large
  fraction of time in Python-side operations (optimizer steps, loss assembly,
  einsum scheduling) that hold the GIL; threads would serialize those.
  `multiprocessing` with the **spawn** start method gives real parallelism and
  is the CUDA-safe choice on Linux (fork + an initialized CUDA context in the
  parent is unsafe). Each worker imports fresh and builds its own model.
  - Alternative: threads — simpler, but likely little speedup for this
    workload; revisit only if spawn proves too heavy.
- **`max_parallel_variants: int = 1`** in `ExperimentConfig`, CLI
  `--parallel N`; workers = min(limit, len(variants)); limit < 1 rejected in
  `__post_init__`. The field lands in `config.json` automatically via the
  existing `asdict` serialization.
- **Worker = `run_variant` as-is.** A worker process runs the existing
  `run_variant(config, variant, device, output_dir, run_id)` and returns its
  metrics dict through a `multiprocessing` pipe/queue; the parent collects
  results in variant order for `summary.json`. All per-variant artifact
  writing (JSON/JSONL/PNG) stays inside `run_variant`, so workers need no new
  output logic.
- **CUDA discipline.** The parent process must not initialize CUDA before
  spawning: `resolve_device("auto")` stays, but any tensor/CUDA work happens
  inside workers. Workers each call `set_seed` and build on the resolved
  device, exactly as the sequential path does — this is what preserves
  determinism.
- **One torch thread per variant, everywhere.** Empirically, letting each
  spawned worker keep torch's default (all cores) oversubscribes the CPU and
  made a 4-worker run ~5x *slower* than sequential; capping threads fixed the
  thrashing, but any thread-count difference between the sequential and worker
  paths changes float reduction order and breaks the identical-metrics
  requirement. So `run_variant` pins `torch.set_num_threads(1)` on every path:
  results are bit-identical between sequential and concurrent training, and
  throughput comes from running variants concurrently, not from per-variant
  threading. Consequence: a single sequential run is somewhat slower on CPU;
  use `--parallel` for wall-clock gains.
- **Progress in workers.** The per-batch tqdm bar is suppressed in worker
  processes (`progress=False`); workers keep the per-epoch summary line,
  prefixed with the variant's run name so interleaved lines stay attributable.
  The parent prints "started/finished <run_name>" per variant.
- **Tracking stays per-worker.** Each worker starts its own MLflow run inside
  `run_variant` (as today); the local sqlite/file store tolerates concurrent
  writers. `config.track` is honored per worker.

## Risks / Trade-offs

- [Spawn overhead per worker (interpreter + CUDA context ≈ seconds)] →
  Negligible against 50–200-epoch trainings; workers are long-lived per
  variant, not per epoch.
- [GPU contention when many workers share one device] → Throughput gains cap
  out well below 4 workers for these tiny models; the limit is user-controlled
  and defaults to 1. No automatic device splitting (out of scope).
- [Interleaved console output] → Variant-prefixed summary lines keep lines
  attributable; bars disabled in workers.
- [A worker crashing kills only its variant] → The parent surfaces the
  worker's exit status and traceback, then fails the invocation loudly rather
  than writing a partial summary.

## Open Questions

*(none)*
