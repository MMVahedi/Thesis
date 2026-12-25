# Proposal

## Why

The imported `compositional-generalization` snapshot contains old coverage
prototypes that explain *why* two subsequences are k-equivalent (shared
complements and witness examples), but the active `compgen` coverage layer only
returns covered sets and cutoffs. Reviewing the old code also showed that its
general graph/sweep logic is already superseded by `compgen/datasets/coverage.py`
and its special-case two-hop/task-vector pieces are separate legacy experiments.
We should promote the genuinely useful evidence capability into the active
coverage layer and ICL coverage runner, and record the disposition of the old
reference coverage material so remaining legacy files stay clearly archived and
historical.

## What Changes

- Add a deterministic, task-agnostic **coverage evidence** API to
  `compgen/datasets/coverage.py` that reports the equivalence witnesses behind
  k-coverage: subset indices, subsequence pair, matching shared complement
  contexts, witness full-sequence pairs, and match count. Keep it dependency-free
  (standard library only) and compatible with existing token tuples/arbitrary
  lengths.
- Add an optional `--coverage-evidence` flag to the `llm_icl_coverage` runner
  that writes a `coverage_evidence.json` artifact summarizing witness evidence
  for distinct positive k-cutoffs observed per variant/repeat; default scoring
  behavior and existing per-item/summary artifact schemas remain unchanged
  (the resolved config records the opt-in flag).
- Update the dataset and runner documentation for the evidence API/flag.
- Record in `references/compositional-generalization/README.md` that the old
  coverage code has been reviewed and dispositioned: general evidence concepts
  were promoted to active code, while legacy pair-only coverage, old two-hop
  generators, and the task-vector experiment remain archived reference material
  and are not active runtime dependencies.

## Capabilities

### New Capabilities

- None.

### Modified Capabilities

- `dataset-layer`: add task-agnostic equivalence evidence/witness analysis over
  observed fixed-length sequences, preserving existing coverage and cutoff
  behavior and workflow constraints.
- `llm-icl-compositional-generalization-experiment`: add optional coverage
  evidence artifact reporting from the existing coverage-stratified runner.
- `repo-structure`: extend the imported reference snapshot contract to require
  a recorded review disposition for the old coverage material.

## Impact

- Code: `compgen/datasets/coverage.py`,
  `compgen/runners/llm_icl_coverage/{config,run,__main__}.py`, and related
  runner/docs files.
- Documentation: `compgen/datasets/README.md`,
  `compgen/runners/llm_icl_coverage/README.md`, and
  `references/compositional-generalization/README.md`.
- Dependencies and runtime: no new dependencies; no changes to existing
  coverage results or default runner behavior; the frozen reference snapshot
  remains non-active and historical.
