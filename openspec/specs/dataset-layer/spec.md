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
