# dataset-layer Specification

## Purpose

Defines how datasets are produced and loaded in the code package: an offline two-layer convention (torch-free generators writing JSON Lines files, torch readers loading them) plus an on-the-fly torch dataset for the fuzzy-logic task that materializes batches directly with the reference train/test/ood function splits.

## Requirements

### Requirement: Offline generation and torch loading are separate layers
Dataset generation and torch loading SHALL remain separate layers: generators under `compgen/datasets/generators/` SHALL be torch-free and SHALL serialize examples to JSON Lines files, and readers under `compgen/datasets/torch_datasets/` SHALL only read those JSON Lines files into `torch.utils.data.Dataset` objects without containing generation logic.

#### Scenario: Generators do not import torch
- **WHEN** the modules under `compgen/datasets/generators/` are inspected
- **THEN** none of them imports `torch` or any torch submodule

#### Scenario: Readers contain no generation logic
- **WHEN** the modules under `compgen/datasets/torch_datasets/` are inspected
- **THEN** each exposes a `torch.utils.data.Dataset` that reads a `.jsonl` file produced by a generator

### Requirement: On-the-fly fuzzy-logic dataset with function splits
The dataset layer SHALL provide a torch-facing on-the-fly fuzzy-logic dataset that samples fresh batches without an intermediate JSON Lines file, partitioning the task's functions into train, test, in-distribution (`id`), and out-of-distribution (`ood`) pools using the reference 50/50 held-out in-distribution split and 25% held-out conjunctions for OOD.

#### Scenario: All four function pools are available and non-empty
- **WHEN** the on-the-fly dataset is constructed for a supported task configuration
- **THEN** it exposes train, test, id, and ood function pools, and each pool is non-empty

#### Scenario: Batches carry inputs, targets, latents, and term identity
- **WHEN** a batch is sampled for a split
- **THEN** it returns inputs of shape `(batch, sequence_length, num_variables + 1)`, regression targets, the sampled formulas ("latents"), their term identifiers, and a per-example baseline mean-squared error

#### Scenario: Sampling is deterministic for a given seed
- **WHEN** the same split, batch index, and seed are sampled twice
- **THEN** the two sampled batches are identical

#### Scenario: Insufficient task configurations are rejected
- **WHEN** a task configuration cannot produce non-empty train, test, and OOD function pools
- **THEN** construction fails with an error stating that the configuration is too small

### Requirement: Supported fuzzy-logic task configurations
The on-the-fly fuzzy-logic dataset SHALL support the reference task configurations: 3 variables with 2 terms, 4 variables with 2 terms, 4 variables with 3 terms, and 5 variables with 2 terms.

#### Scenario: Every reference configuration constructs
- **WHEN** the on-the-fly dataset is constructed for each reference task configuration
- **THEN** construction succeeds

### Requirement: Match3 batches carry no padding mask
The Match3 torch collate function SHALL return a batch mapping containing the padded token inputs, position indices, labels, and per-example sequence geometry, and SHALL NOT include a padding-mask entry in that mapping. Batches SHALL be directly consumable by the model layer without any mask.

#### Scenario: No mask entry is produced
- **WHEN** a batch of variable-length Match3 sequences is collated
- **THEN** the returned mapping contains the padded inputs, positions, labels, and geometry, and contains no batch-mask entry

#### Scenario: Collated batch is consumable directly
- **WHEN** a collated Match3 batch is passed to a task model's forward
- **THEN** it is accepted without any mask being read or supplied

### Requirement: Composition dataset generator

The dataset layer SHALL provide a torch-free composition-task generator that
reproduces the GrokkedTransformer reference split logic for the default two-hop
setting and writes JSON Lines files following the package's offline-dataset
convention. The generator SHALL accept configurable entity count, relation count,
out-degree, ID/OOD split ratio, inferred chain hop count, inferred downsampling
ratio(s), test/probe sample sizes, and seed. The hop count SHALL default to `2`,
control the number of relation edges in every inferred fact, and be at least `2`.
It SHALL produce atomic facts (`(head, relation) -> tail`), inferred chains of
exactly the configured hop count (`(head, r1, ..., r_hop) -> tail`), ID/OOD atomic
splits, and inferred examples partitioned into train, in-distribution test, and
OOD test categories. An inferred chain's supporting atomic facts are the hop
individual atomic edges making up the chain; a chain is ID only when every
supporting fact is an ID atomic, and OOD only when every supporting fact is a
held-out OOD atomic, with mixed chains excluded as in the reference two-hop
logic. Each serialized record SHALL contain the prefix input text, target text
equal to the prefix plus the answer token and `</a>`, and a `type` label. The
generator SHALL write train, valid, and test splits and the vocabulary of unique
special tokens, and SHALL be deterministic for a fixed seed. Higher hop counts
SHALL be generated deterministically with work bounded by the requested output
counts when full chain enumeration would be impractical, while the default
two-hop configuration SHALL preserve the reference split logic and output.

#### Scenario: Generator is torch-free and deterministic
- **WHEN** the composition generator modules are imported and generation is run twice
  with the same configuration and seed
- **THEN** no torch module is imported and both runs produce identical records and
  vocabulary

#### Scenario: Reference split categories are produced
- **WHEN** the generator is run with its reference-style configuration
- **THEN** the train split contains ID and OOD atomic facts plus downsampled
  inferred facts, the valid split contains OOD inferred facts, and the test probes
  contain records labeled `id_atomic`, `ood_atomic`, `train_inferred`,
  `test_inferred_iid`, and `test_inferred_ood`

#### Scenario: Inferred facts respect the ID/OOD partition
- **WHEN** inferred examples are generated from the atomic knowledge base
- **THEN** an inferred example whose supporting atomic fact is held out is not
  placed in the training-inferred category, and an OOD inferred example has all of
  its supporting facts held out

#### Scenario: Downsampling ratio is configurable
- **WHEN** the inferred downsampling ratio is supplied
- **THEN** the number of training inferred examples follows that ratio relative to
  the ID atomic fact count, and multiple ratios may be requested as separate dataset
  outputs

#### Scenario: Hop count controls inferred chain length
- **WHEN** the generator is configured with a hop count greater than `2`
- **THEN** every inferred input contains that many relation tokens after the head
  entity, every inferred target appends the final tail entity and `</a>`, and
  atomic facts remain single-hop `(head, relation) -> tail` examples

#### Scenario: Default hop count preserves two-hop behavior
- **WHEN** the generator is run with the default hop count and a fixed seed
- **THEN** its produced records, counts, and vocabulary match the prior two-hop
  reference output

#### Scenario: Invalid hop count is rejected
- **WHEN** the generator is configured with a hop count below `2` or a non-integer
  hop count
- **THEN** construction fails with a validation error

#### Scenario: Higher hop counts use deterministic bounded generation
- **WHEN** the generator is run for a larger hop count and seed more than once
- **THEN** it completes without exhaustive chain enumeration, produces identical
  records across runs, and still populates the available split categories

### Requirement: Composition torch dataset reader

The dataset layer SHALL provide a torch dataset reader that loads only the
composition generator's JSON Lines outputs and exposes tokenized examples for the
causal decoder and baseline experiment. Generation logic SHALL NOT live in the
reader. Each example SHALL map prefix and target text into token ids, form
prefix-masked labels so loss is computed only on the answer continuation, and carry
per-example term identifiers for the contrastive objective. Collation SHALL pad
sequences and labels deterministically, using an ignore label for padding and prefix
positions.

#### Scenario: Reader loads generator output without generating
- **WHEN** the composition torch dataset is pointed at a generated dataset directory
- **THEN** it reads the JSON Lines records and vocabulary and exposes tokenized
  examples without containing any fact-generation code

#### Scenario: Labels mask the prefix and padding
- **WHEN** a batch of variable-length or fixed-length composition examples is
  collated
- **THEN** label positions in the input prefix and padding positions are ignored by
  the causal loss while answer continuation positions retain their target token ids

#### Scenario: Term identifiers are carried in batches
- **WHEN** a composition batch is collated
- **THEN** it contains per-example term identifiers suitable for the shared-term
  contrastive loss, in addition to token ids and labels

#### Scenario: Deterministic batches for a fixed seed
- **WHEN** the same split, sampling order, and seed are read twice
- **THEN** the resulting batches are identical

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
