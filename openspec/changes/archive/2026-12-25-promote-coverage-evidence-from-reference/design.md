# Design

## Context

See `proposal.md` for motivation and the delta specs for required behavior.

- `compgen/datasets/coverage.py` is a standard-library, task-agnostic coverage
  implementation. It validates observed pairs, builds per-subset behavior maps
  (`_build_behaviors`), derives functional k-equivalence, and computes lazy
  coverage/cutoffs. It currently exposes `compute_coverage` and
  `compute_cutoffs` and no evidence detail.
- `compgen/runners/llm_icl_coverage/` generates deterministic task instances,
  samples demonstrations per variant/repeat, calls `compute_cutoffs` against
  exactly the sampled demonstrations, then queries the model and writes
  `config.json`, `items.jsonl`, and `summary.json` under a UUID run directory.
- The old `references/compositional-generalization/code/coverage/` scripts
  contain task-specific int/JSON/networkx prototypes. The general evidence idea
  is useful, but the raw implementations are not compatible with active package
  imports, dependencies, or data conventions and remain frozen historical
  reference material.

## Goals / Non-Goals

**Goals:**
- Expose deterministic equivalence-evidence records from active coverage
  analysis without changing existing coverage/cutoff semantics.
- Let the existing ICL coverage runner emit optional evidence for the exact
  demonstration sets it actually renders, with no effect on requests or scoring.
- Record a clear review disposition of all old coverage/task-vector material in
  the reference provenance document.

**Non-Goals:**
- Promoting old `coverage/simple/determine_coverage.py` pair-only semantics.
- Promoting old two-hop generators (`coverage/twohop.py`,
  `coverage/simple/twohop.py`, `function/twohop.py`) or any old CLI scripts.
- Promoting the task-vector experiment (`task_vector/`, `dataset/`, `icl/`,
  `evaluation/`, `experiment/`).
- Adding dependencies, changing existing coverage algorithms/results, adding
  per-item evidence fields, or computing evidence by default.

## Decisions

### 1. Add a separate evidence record and function in `coverage.py`

Add a frozen dataclass (working name `CoverageEvidence`) with token-sequence
fields:

- `subset_indices: Tuple[int, ...]` — sorted index subset `I`;
- `subsequence_a: SequenceT`, `subsequence_b: SequenceT` — canonical ordered
  pair (`subsequence_a <= subsequence_b`) with identical pairs skipped;
- `shared_complements: Tuple[SequenceT, ...]` — sorted complement contexts
  whose outputs agree for both subsequences;
- `matching_count: int` — `len(shared_complements)`;
- `witness_pairs: Tuple[Tuple[SequenceT, SequenceT], ...]` — full observed
  sequence pairs reconstructed for each sorted complement, aligned one-to-one
  with `shared_complements`.

Expose `compute_coverage_evidence(observed, k, sequence_length=None)` returning
a tuple sorted by `(subset_indices, subsequence_a, subsequence_b)`. Validate
`k` and input/sequence lengths the same way as `compute_coverage`; reuse
`_validate_observed`, `_resolve_length`, and `_build_behaviors` so evidence and
existing coverage use the same behavioral definition. For each subset, examine
unordered subsequence pairs; if they have at least `k` shared complements and
every shared complement has matching outputs, emit one record with those
complements and reconstructed witness pairs. Any conflicting shared complement
excludes the pair. Empty observed input yields an empty tuple.

Why this shape: the coverage layer has no dataset IDs, so full token sequences
are the natural witnesses; this keeps the API task-agnostic and JSON-serializable
through the runner. Keeping evidence separate from `QueryCoverage` preserves the
existing cutoff API and avoids paying evidence cost unless requested. This
promotes the useful concept from the old evidence script while dropping
networkx, integer-only parsing, ID assumptions, and script-level file I/O.

### 2. Runner evidence is opt-in and derived from each rendered demonstration set

Add `coverage_evidence: bool = False` to `ExperimentConfig` and a
`--coverage-evidence` boolean CLI flag wired through `config_from_args`. The
resolved config naturally records the option.

During `_build_items`, after sampling `demonstrations` and computing `cutoffs`,
if the flag is enabled compute evidence only for the sorted distinct positive
`k_cutoff` values in that variant/repeat, using the same `observed` list and
`sequence_length` already used by `compute_cutoffs`. Emit flat JSON records
(each tagged with `variant`, `repeat`, `k`, and evidence fields) under one
run-level `coverage_evidence.json` object with `run_id` and `records`. Compute
before/independently of model calls so no extra requests are issued and item,
summary, or scoring data is untouched. Write the artifact whenever the flag is
enabled (even with an empty `records` list); omit it otherwise. Deduplicating
per distinct positive cutoff per variant/repeat bounds cost and avoids duplicate
evidence for every query.

### 3. Documentation and reference disposition

Update `compgen/datasets/README.md` with a small evidence example and field
semantics/cost note; update `compgen/runners/llm_icl_coverage/README.md` with
the flag, artifact schema, and smoke example; add a review-disposition section
to `references/compositional-generalization/README.md` mapping each old
coverage/task-vector area to `promoted`, `superseded`, or `archived/not
promoted`, explicitly noting what remains non-active historical reference.

### 4. Verification approach

There is no existing test suite, so verify with focused standard-library/Python
checks: tiny hand-built observed sets for evidence count/conflicts/determinism,
error cases, regression equality for existing coverage/cutoffs, JSON
serialization of evidence, and the mock-endpoint smoke runner with and without
`--coverage-evidence` checking artifacts and request counts. Also verify no new
dependencies/imports from `references/` and that docs paths/commands exist.

## Risks / Trade-offs

- **Combinatorial evidence size** → evidence is opt-in in the runner, computed
  only for distinct positive cutoffs, and remains a separate API; default runs
  and existing APIs pay no cost.
- **Adding a config field changes `config.json`** → additive boolean with
  default `false`; item/summary schemas and scoring are explicitly unchanged,
  and docs call out the new resolved config field.
- **Old and new semantics differ** → do not port old pair-only/special-case
  metrics; explicitly document them as archived legacy behavior so future work
  does not confuse them with general k-coverage.
- **Witness pairs lack dataset IDs** → intentional for task-agnostic layer;
  runner callers can correlate via sequence content/query records, while old
  ID-based experiments stay reference-only.
- **Determinism divergence if sets leak into output** → always sort subset
  indices, complement contexts, witness pairs, and evidence records.

## Migration Plan

Additive change only. Existing calls and runner defaults remain compatible.
Rollback is removing the evidence API/flag/artifact code and restoring the
provenance doc; no persisted data migration is required.

## Open Questions

None.
