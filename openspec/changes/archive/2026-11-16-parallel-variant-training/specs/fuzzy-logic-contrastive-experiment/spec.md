# Spec Delta

## MODIFIED Requirements

### Requirement: Four-model comparison

The experiment SHALL train exactly four models in a single configuration: a
softmax-attention model and a linear-attention model, each with the contrastive
coefficient set to zero and with a single positive coefficient, holding every
other setting equal across the four. The experiment SHALL train these variants
with a configurable maximum number of variants trained simultaneously,
defaulting to one (sequential). When the limit exceeds one, the experiment
SHALL train variants concurrently in separate worker processes, up to the
limit, and each worker SHALL produce its variant's complete result — training,
evaluation, and its own per-variant artifacts — exactly as the sequential path
does.

#### Scenario: Four variants are produced
- **WHEN** the experiment is run with its default configuration
- **THEN** it produces results for softmax and linear attention, each with a zero and a positive contrastive coefficient

#### Scenario: Only the attention architecture and coefficient vary
- **WHEN** the configurations of the four models are compared
- **THEN** they are identical except for the attention architecture and the contrastive coefficient

#### Scenario: Zero coefficient reduces to the task loss
- **WHEN** a model is trained with a zero contrastive coefficient
- **THEN** its objective equals the regression task loss and no contrastive term contributes

#### Scenario: Sequential by default
- **WHEN** the experiment is run without a parallelism override
- **THEN** its variants train one after another, as before this capability existed

#### Scenario: Concurrent training under the limit
- **WHEN** the experiment is run with a maximum-simultaneous-variants limit above one
- **THEN** no more than that many variants train at any moment, and all four variants complete with their per-variant artifacts written

#### Scenario: Parallel results match sequential results
- **WHEN** a variant is trained under concurrent scheduling and the same variant is trained sequentially with the same seed and configuration
- **THEN** the recorded metrics are identical, independent of scheduling order

#### Scenario: Excess limit is harmless
- **WHEN** the maximum-simultaneous-variants limit exceeds the number of variants
- **THEN** all variants train concurrently and the run completes normally
