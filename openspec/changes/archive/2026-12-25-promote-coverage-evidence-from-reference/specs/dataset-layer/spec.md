# Spec Delta

## ADDED Requirements

### Requirement: Coverage equivalence evidence
The task-agnostic coverage analysis SHALL provide an evidence/witness
capability alongside coverage and cutoff computation. Given observed
fixed-length token sequences with outputs and an evidence threshold `k >= 1`,
it SHALL report functionally k-equivalent subsequence pairs together with their
index subset, ordered subsequence pair, number of matching shared-complement
contexts, the shared complement contexts whose outputs agree, and witness pairs
of observed full sequences realizing those contexts. Evidence reporting SHALL be
deterministic, reject invalid `k` and inconsistent sequence lengths, omit pairs
with fewer than `k` shared complements or any conflicting shared-complement
output, use plain token sequences with no task-specific or torch dependency,
and remain optional so existing coverage and cutoff behavior is unchanged.

#### Scenario: Witness evidence is reported for a known equivalence
- **WHEN** the coverage analysis is asked for evidence at `k` on a
  hand-constructed observed set with a known k-equivalent subsequence pair
- **THEN** it reports the subset indices, subsequence pair, matching count,
  shared complement contexts, and witness full-sequence pairs, and a higher
  threshold `k + 1` omits the pair when only `k` shared complements exist

#### Scenario: Conflicting shared contexts exclude evidence
- **WHEN** two subsequences share a context whose observed outputs conflict
- **THEN** no evidence record for that pair is reported at any `k`

#### Scenario: Evidence is deterministic and task-agnostic
- **WHEN** evidence is computed twice for the same observed set and `k`, including
  across different fixed sequence lengths and non-numeric token alphabets
- **THEN** both calls return identical records and ordering without
  structure-specific code

#### Scenario: Invalid evidence requests fail validation
- **WHEN** evidence is requested with `k` below 1, a non-integer `k`, or
  observed/query sequences of inconsistent lengths
- **THEN** the request fails with a validation error

#### Scenario: Existing coverage and cutoff behavior is preserved
- **WHEN** existing coverage and cutoff calls are made without requesting
  evidence
- **THEN** they return the same covered sets, cutoffs, and validation behavior as
  before
