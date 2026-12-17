# Spec Delta

## ADDED Requirements

### Requirement: Composition dataset generator

The dataset layer SHALL provide a torch-free composition-task generator that
reproduces the GrokkedTransformer reference split logic and writes JSON Lines files
following the package's offline-dataset convention. The generator SHALL accept
configurable entity count, relation count, out-degree, ID/OOD split ratio, inferred
downsampling ratio(s), test/probe sample sizes, and seed. It SHALL produce atomic
facts (`(head, relation) -> tail`), inferred two-hop facts (`(head, r1, r2) -> tail`),
ID/OOD atomic splits, and inferred examples partitioned into train, in-distribution
test, and OOD test categories. Each serialized record SHALL contain the prefix input
text, target text equal to the prefix plus the answer token and `</a>`,
and a `type` label. The generator SHALL write train, valid, and test splits and the
vocabulary of unique special tokens, and SHALL be deterministic for a fixed seed.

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
  placed in the training-inferred category, and an OOD inferred example has both
  supporting facts held out

#### Scenario: Downsampling ratio is configurable
- **WHEN** the inferred downsampling ratio is supplied
- **THEN** the number of training inferred examples follows that ratio relative to
  the ID atomic fact count, and multiple ratios may be requested as separate dataset
  outputs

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
