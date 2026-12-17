# Spec Delta

## MODIFIED Requirements

### Requirement: Small adjustable defaults

The experiment SHALL default to a small dataset size and a single batch size so
the four-model comparison runs quickly, and SHALL expose its task, dataset
size, batch size, contrastive coefficient, contrastive representation,
temperature, positive-matching mode, and seed as configuration rather than
hard-coding them. The positive-matching mode SHALL select how term identity
defines positive pairs (any position by default, or the same column index of
the term-identifier sequence) and SHALL be passed through to the loss for every
model with a positive contrastive coefficient and recorded among the tracked
run parameters.

#### Scenario: Defaults are small
- **WHEN** the experiment is run without overrides
- **THEN** it uses a small training/evaluation dataset size and a single batch size

#### Scenario: Configuration is adjustable
- **WHEN** the dataset size, batch size, contrastive coefficient, contrastive representation, temperature, positive-matching mode, or seed is supplied
- **THEN** the experiment uses the supplied values

#### Scenario: The representation is configurable
- **WHEN** a contrastive representation other than the default is supplied
- **THEN** the experiment computes the contrastive term over that representation for every model with a positive contrastive coefficient

#### Scenario: The positive-matching mode is configurable
- **WHEN** a positive-matching mode other than the default is supplied
- **THEN** the experiment computes the contrastive term's positive pairs under that mode for every model with a positive contrastive coefficient, and records the mode among the tracked run parameters

#### Scenario: The default mode is unchanged
- **WHEN** the experiment is run without a positive-matching-mode override
- **THEN** positive pairs are selected exactly as before this option existed
