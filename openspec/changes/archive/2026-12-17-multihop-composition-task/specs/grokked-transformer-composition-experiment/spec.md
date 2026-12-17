# GrokkedTransformer Composition Experiment Delta

## ADDED Requirements

### Requirement: Configurable inferred hop count

The composition experiment SHALL expose a configurable inferred-chain hop count
through its resolved experiment configuration and command-line interface, defaulting
to `2` to preserve the paper's two-hop setup. The value SHALL be forwarded to the
composition dataset generator, recorded in the run configuration, and rejected when
it is not an integer of at least `2`. The experiment SHALL ensure the configured
sequence/block size is large enough to hold a complete generated composition example
for the configured hop count instead of silently truncating records during
collation.

#### Scenario: Hop count is passed to generation and recorded
- **WHEN** the experiment is run with a hop count other than `2` and data generation
  enabled
- **THEN** the generated dataset contains inferred chains of that hop count and the
  run's resolved configuration records the supplied value

#### Scenario: CLI exposes the hop count
- **WHEN** the command-line entry point is invoked with `--num-hops`
- **THEN** the resolved experiment configuration uses the supplied hop count

#### Scenario: Default preserves two-hop datasets
- **WHEN** the experiment is run without overriding the hop count
- **THEN** dataset generation uses two-hop inferred facts and resolves the existing
  two-hop dataset directory naming convention

#### Scenario: Non-default hop datasets are kept separate
- **WHEN** datasets are generated for different hop counts with otherwise identical
  settings
- **THEN** they resolve to distinct dataset directories so a two-hop dataset cannot
  be silently reused as a multi-hop dataset

#### Scenario: Inadequate block size is rejected
- **WHEN** the configured block size is smaller than the token length required by
  a composition example with all configured hops, its head and tail entities, and
  the closing answer token
- **THEN** experiment configuration fails with a validation error before training

#### Scenario: Probe breakdown works for multi-hop data
- **WHEN** a multi-hop experiment evaluates its validation and test splits
- **THEN** metrics are still reported for the probe type labels present in the
  generated test set (`id_atomic`, `ood_atomic`, `train_inferred`,
  `test_inferred_iid`, `test_inferred_ood`) without assuming two-hop sequence
  lengths
