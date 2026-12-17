# Tasks

## 1. Composition generator hop count

- [x] 1.1 Add `num_hops: int = 2` to `CompositionConfig` with validation that it is an integer at least `2`, and keep serialization/`asdict` metadata working; verify invalid values (`1`, `"3"`, non-integer) raise `ValueError`.
- [x] 1.2 Refactor `CompositionGenerator.generate` to keep the existing `num_hops == 2` loops and RNG ordering exactly, and implement seeded deterministic bounded chain sampling for `num_hops > 2` using ID-only and OOD-only adjacency sets with deduplication and all-supporting-fact ID/OOD classification; verify a two-hop run with a fixed seed matches the previous records/counts/vocab and a three-hop run is identical across two executions.
- [x] 1.3 Extend `CompositionGenerator.dataset_dir_name` to keep `composition.<entities>.<relations>.<phi>` for `num_hops == 2` and append a distinct hop marker for other hop counts; verify two-hop and three-hop configs produce different directory names.
- [x] 1.4 Update the composition generator module docstring and `compgen/datasets/README.md` composition parameters/example to document `num_hops`, chain token format, default two-hop behavior, and stability; verify documented example runs and generated record lengths match `num_hops + 3` tokens.

## 2. Experiment configuration and CLI

- [x] 2.1 Add `num_hops: int = 2` to `ExperimentConfig` with validation of the integer/minimum and `block_size >= num_hops + 3`, forward it into dataset config, and ensure resolved config JSON includes it; verify an invalid block size (for example `num_hops=8`, `block_size=10`) fails and a valid config serializes `num_hops`.
- [x] 2.2 Pass the hop count into dataset directory resolution/generation so non-default hops resolve to their hop-marked directory while default two-hop keeps the legacy path; verify `resolve_dataset_dir` differs for two vs three hops and `ensure_dataset` generates/loads the matching directory.
- [x] 2.3 Add `--num-hops` to the CLI parser and wire it into `config_from_args`; verify parsing `--num-hops 3` yields `ExperimentConfig.num_hops == 3` and omitting it yields `2`.
- [x] 2.4 Confirm probe splitting and metric breakdown remain label-driven for multi-hop records, adding any necessary handling if the `PROBE_TYPES` loop assumes absent probe categories; verify a smoke multi-hop test/eval run reports available probe types without errors.
- [x] 2.5 Update `compgen/runners/grokked_composition/README.md` with hop count usage and dataset directory/reuse notes; verify the documented invocation and directory example match actual CLI behavior.

## 3. End-to-end integration checks

- [x] 3.1 Run the smoke preset with a multi-hop setting (for example `--num-hops 3` with a sufficient `--block-size`) end to end from the repository root and verify training/evaluation completes, predictions are generated, run `config.json` records the hop count, and dataset directory is hop-distinct.
- [x] 3.2 Run the default two-hop smoke preset with a new data directory and verify it completes with unchanged two-hop records/probe metrics and legacy dataset directory naming.
- [x] 3.3 Run `openspec validate "multihop-composition-task" --strict` and verify the change remains valid after implementation.
