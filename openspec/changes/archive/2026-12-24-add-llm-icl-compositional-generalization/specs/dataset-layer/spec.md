# Spec Delta

## ADDED Requirements

### Requirement: ICL compositional task generator

The dataset layer SHALL provide a torch-free generator for the four controlled
compositional task structures — 2-HOP, PARALLEL-2-HOP, 3-HOP, and NON-TREE —
parameterised by token-set size, seen-domain fraction (default 0.7), sample
sizes, and seed. It SHALL construct the hidden primitive functions as random
mappings over the token set: 2-HOP with two binary functions over inputs
`(x1, x2, x3)` and `t = f2(f1(x1, x2), x3)`; PARALLEL-2-HOP with three binary
functions over `(x1, x2, x3, x4)` combining two parallel first hops; 3-HOP with
three binary functions over a three-step chain using four inputs; and NON-TREE
with a binary `f1` and a ternary `f2` over `(x1, x2, x3)` and
`t = f2(f1(x1, x2), x2, x3)`, so `x2` reaches the output through two paths. It
SHALL designate a seen subset of each primitive function's domain and produce:
a demonstration pool of tuples whose primitive applications are all on seen
inputs; an in-context in-distribution (ID) test set whose primitive
applications are seen in other contexts but whose overall input–output
combination is absent from the demonstration pool; and an out-of-coverage test
set in which at least one primitive application is never observed in the
demonstration pool. Records SHALL expose the task instance (primitive
mappings), input tokens, final output token, intermediate state token(s) for
chain-of-thought formatting, and the split label, and SHALL be serialisable to
JSON Lines following the offline-dataset convention. Generation SHALL be
deterministic for a fixed configuration and seed.

#### Scenario: Generator is torch-free and deterministic
- **WHEN** the ICL composition generator modules are imported and generation is
  run twice with the same configuration and seed
- **THEN** no torch module is imported and both runs produce identical tasks,
  splits, and records

#### Scenario: Task structures match the reference definitions
- **WHEN** each task structure is generated with a small token set
- **THEN** every demonstration and test record satisfies that structure's input
  arity and composition (including the NON-TREE double path of `x2`), and its
  output token equals the composed primitive functions' value

#### Scenario: Splits respect the seen-domain definitions
- **WHEN** the demonstration pool, in-context ID test set, and out-of-coverage
  test set are generated
- **THEN** every demonstration uses only seen primitive applications, every ID
  test item uses only seen primitive applications but is absent from the
  demonstration pool, and every out-of-coverage item uses at least one unseen
  primitive application

#### Scenario: Intermediate tokens accompany CoT records
- **WHEN** a generated record is inspected
- **THEN** it carries the intermediate primitive output token(s) matching the
  task structure alongside the final output token

### Requirement: Task-agnostic k-coverage analysis

The dataset layer SHALL provide a task-agnostic coverage analysis for
fixed-length discrete-sequence tasks. Given observed example sequences with
their output tokens and an evidence threshold `k >= 1`, it SHALL determine
which pairs of subsequences are functionally k-equivalent (at least k distinct
co-occurrences across shared complement contexts, with consistent outputs),
construct the substitution graph over input sequences, and compute the
k-coverage as the set of input sequences connected to at least one observed
example. For a query sequence it SHALL compute the k-cutoff: the largest `k`
for which the query lies in the k-coverage of the observed set, or 0 when the
query is outside 1-coverage. The analysis SHALL work for arbitrary fixed
sequence lengths and token alphabets, be deterministic, and report per-query
coverage status and cutoff.

#### Scenario: Hand-checked tiny task yields expected coverage and cutoffs
- **WHEN** the analysis is run on a tiny hand-constructed observed set with a
  known functional equivalence witnessed in a known number of shared contexts
- **THEN** covered queries receive the expected k-cutoff, queries outside
  1-coverage receive 0, and the covered set matches the substitution-graph
  connected components containing observed examples

#### Scenario: Coverage is monotone in the evidence threshold
- **WHEN** coverage is computed for increasing values of `k`
- **THEN** k+1-coverage is a subset of k-coverage, and each query's k-cutoff is
  the largest `k` for which the query lies in k-coverage

#### Scenario: Inconsistent outputs block an equivalence
- **WHEN** two subsequences appear in the same contexts but yield different
  output tokens in some shared context
- **THEN** they are not treated as functionally equivalent at any `k` and no
  substitution edge is created from that pair

#### Scenario: Works across sequence lengths and alphabets
- **WHEN** the analysis is invoked on tasks of different sequence lengths and
  non-numeric token alphabets
- **THEN** it produces consistent coverage and k-cutoff results without
  structure-specific code
