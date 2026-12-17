# Dataset Layer Delta

## MODIFIED Requirements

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
