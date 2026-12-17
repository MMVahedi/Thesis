# grokked-transformer-composition-experiment Specification

## Purpose

Provides a runnable entry point for the GrokkedTransformer composition task that
reproduces the paper's full-scale baseline training setup and compares our attention
architectures and response-token attention-code contrastive objective on it.

## Requirements

### Requirement: Runnable composition experiment entry point

The package SHALL provide a runnable experiment entry point for the
GrokkedTransformer composition task under the code package, runnable from the
repository root, that composes the package's composition dataset generator, torch
dataset reader, composition causal-decoder model, combined loss, training layer, and
tracking layer. It SHALL NOT reimplement model, dataset-generation, loss, or
tracking behavior.

#### Scenario: Runs end to end from the repository root
- **WHEN** the experiment module is run from the repository root with any supported
  configuration
- **THEN** it generates or loads the dataset, constructs the configured model,
  trains, evaluates, writes artifacts, and exits successfully

#### Scenario: Composes existing package layers
- **WHEN** the experiment's imports and construction of dataset, model, loss, and
  training are inspected
- **THEN** each is obtained from the corresponding package layer rather than defined
  inside the runner

### Requirement: Full paper-scale baseline configuration

The experiment SHALL expose the GrokkedTransformer main composition configuration
with defaults matching the reference training script and a configurable paper-scale
run: composition data selection (including downsampling ratio and layer count),
sequence/block size 10, train and eval batch size 512, learning rate 1e-4, warmup
2000 with a constant schedule after warmup, AdamW weight decay 0.01, fp16, maximum
1,500,000 optimizer steps, fresh model initialization, added dataset vocabulary
tokens, regular checkpoints every 50,000 steps, dense early checkpoints every 2,000
steps through 40,000 steps, and evaluation and test prediction during training.
The experiment SHALL support running that preset for the full 1,500,000 steps, and
acceptance verification SHALL use a reduced-step GPU run of the same paper-scale
model/training configuration (paper widths, reserved vocabulary, fp16, batch size,
optimizer, and schedule) to confirm the full pipeline completes and produces
checkpoints, validation metrics, and test predictions.

#### Scenario: Reduced-budget paper-config GPU run completes
- **WHEN** the experiment is run on GPU with the paper-scale model/training
  configuration and a reduced step limit (with matching checkpoint/evaluation
  cadence)
- **THEN** it completes the configured steps, writes checkpoints, and produces
  validation metrics, probe breakdown metrics, and test predictions without error

#### Scenario: Defaults match the reference script
- **WHEN** the resolved experiment configuration is inspected without overrides
- **THEN** its optimizer, schedule, batch size, sequence length, step limit,
  precision, checkpoint cadence, and initialization values match the reference main
  experiment, with the full 1,500,000-step paper preset exposed and overridable by
  step/batch/cadence flags for reduced-budget verification

#### Scenario: Configuration is adjustable
- **WHEN** any exposed option (dataset size/ratio, model layer count, widths, seed,
  step limit, batch size, learning rate, weight decay, or checkpoint cadence) is
  supplied
- **THEN** the experiment uses the supplied value and records it in the run
  directory

#### Scenario: Data can be generated or reused
- **WHEN** the experiment is configured with a dataset directory that already
  contains generated files
- **THEN** it reuses those files; when configured to generate, it produces them with
  the composition generator

### Requirement: Composition evaluation metrics

The experiment SHALL report task metrics for the composition splits: exact-match
accuracy on the validation split, training loss and accuracy, and probe exact-match
accuracy broken down by probe type (`id_atomic`, `ood_atomic`, `train_inferred`,
`test_inferred_iid`, `test_inferred_ood`). Metrics SHALL be computed during
periodic evaluation/prediction and recorded with their training step, and the run
SHALL be logged through the package's experiment-tracking layer.

#### Scenario: Probe accuracy is broken down by type
- **WHEN** prediction is run on the composition test probes
- **THEN** exact-match accuracy is reported for each probe type present in the test
  set

#### Scenario: Metrics are recorded per step and tracked
- **WHEN** evaluation or prediction occurs at a configured training step
- **THEN** the metrics are associated with that step in written outputs and logged
  through the tracking layer

### Requirement: Method comparison variants

The experiment SHALL support a configurable comparison mode where variants share
all training, data, and model settings except the attention architecture and the
response-token attention-code contrastive coefficient. Each variant SHALL be
selected by typed configuration (attention architecture enum member, contrastive
coefficient, contrastive representation, temperature, and positive-matching mode),
with the contrastive term added to the next-token cross-entropy task loss through the
package's shared-term contrastive combination. The contrastive representation SHALL
be derived from the final decoder layer's attention weights: flattened full
attention, the final response token's attention row, or the final response token's
attention to itself across heads (default). Term identities SHALL come from the
composition dataset reader. A zero contrastive coefficient SHALL reduce exactly to
the task loss.

#### Scenario: Variants differ only in configured methods
- **WHEN** the comparison mode is run over multiple variants
- **THEN** every variant uses the same data, optimizer, and model settings except
  its configured attention architecture and contrastive coefficient

#### Scenario: Contrastive term is combined with the task loss
- **WHEN** a variant has a positive contrastive coefficient
- **THEN** its training objective is the task cross-entropy loss plus the
  coefficient times the shared-term contrastive loss over the selected final-layer
  attention representation, and its diagnostics are recorded

#### Scenario: Zero coefficient reduces to baseline
- **WHEN** a variant has a zero contrastive coefficient
- **THEN** its objective equals the composition task cross-entropy loss and no
  contrastive term contributes

#### Scenario: Representation is configurable
- **WHEN** a contrastive representation other than the default is supplied
- **THEN** the contrastive term uses that representation for every positive-coefficient
  variant

#### Scenario: Variant artifacts are written
- **WHEN** a comparison variant finishes training
- **THEN** its metrics, per-step history, configuration, and checkpoints/artifacts
  are written under a unique run directory, and an aggregate summary lists each
  variant's name and final metrics
