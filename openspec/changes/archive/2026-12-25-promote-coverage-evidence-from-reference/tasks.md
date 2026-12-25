# Tasks

## 1. Coverage evidence core

- [x] 1.1 Implement `CoverageEvidence` and `compute_coverage_evidence` in `compgen/datasets/coverage.py` using the existing observed-table validation, sequence-length resolution, and behavior-map logic; verify with inline `venv/bin/python` assertions on a hand-built observed set that evidence at `k` reports the expected subset, canonical subsequence pair, sorted complements, witness full-sequence pairs, and count, that `k + 1` omits it, conflicting shared complements are excluded, repeated calls are identical, non-numeric/other-length inputs work, invalid `k`/lengths raise `ValueError`, and existing `compute_coverage`/`compute_cutoffs` outputs are unchanged; confirm the module still imports no torch or third-party dependencies.
- [x] 1.2 Document the evidence API in `compgen/datasets/README.md` with its record fields, deterministic ordering, conflict exclusion, and opt-in cost note; verify the documented example runs from the repo root and every documented path exists.

## 2. Optional ICL runner evidence artifact

- [x] 2.1 Add the `coverage_evidence: bool = False` configuration setting and the `--coverage-evidence` CLI flag wiring in `compgen/runners/llm_icl_coverage/config.py` and `__main__.py`; verify with inline `venv/bin/python` checks that the default resolves to `false`, passing the flag resolves to `true`, and `config.json` serialization includes the boolean option.
- [x] 2.2 Wire optional evidence collection into `compgen/runners/llm_icl_coverage/run.py` so each variant/repeat computes evidence only for its distinct positive `k_cutoff` values against its own sampled demonstration set and writes run-level `coverage_evidence.json` with `run_id` and flat records tagged by variant, repeat, and `k`; verify via `MockEndpoint` in a temporary output/cache directory that the opt-in run writes the artifact, the default run omits it, item/summary data and scoring are unchanged, request counts are equal with the flag off/on, and a variant with only cutoff-0 queries produces no positive-k records.
- [x] 2.3 Document the `--coverage-evidence` flag, artifact schema, default-off behavior, and smoke example in `compgen/runners/llm_icl_coverage/README.md`; verify the documented command runs and produces `coverage_evidence.json` in a temporary output directory.

## 3. Reference coverage disposition

- [x] 3.1 Add a review-disposition section to `references/compositional-generalization/README.md` mapping the old coverage/task-vector files to `promoted`, `superseded`, or `archived/not promoted`, identifying the new active evidence API/runner artifact and explicitly marking legacy pair-only coverage, old two-hop generators, and the task-vector experiment as considered archived historical reference; verify every referenced old path exists and that active `compgen/` code does not import from `references/`.

## 4. Integration verification

- [x] 4.1 Run end-to-end checks: `openspec validate "promote-coverage-evidence-from-reference" --strict`; run the ICL smoke path with and without `--coverage-evidence` against the local mock endpoint and inspect artifacts; confirm `requirements.txt` is unchanged and import searches find no `references/compositional-generalization` imports in active `compgen/` code, and confirm the old reference `code/` tree still matches `../compositional-generalization/code` byte-for-byte.
