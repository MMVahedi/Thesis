# fuzzy-logic-contrastive-experiment Specification

## Purpose

Provides a runnable fuzzy-logic experiment that composes the package's model,
dataset, loss, training, and tracking layers to train and evaluate four model
variants — softmax and linear attention, each without and with the proposed
response-token attention-code contrastive term — on the reference task splits.

## Requirements

### Requirement: Runnable fuzzy-logic contrastive experiment

The package SHALL provide a runnable experiment entry point that composes the
existing fuzzy-logic task model, on-the-fly fuzzy-logic dataset, shared-term
contrastive loss, training engine, and experiment tracking. The entry point
SHALL live under the code package, SHALL be runnable from the repository root,
and SHALL NOT reimplement any model, dataset, loss, or training behavior.

#### Scenario: Runs end to end for a reference task
- **WHEN** the experiment is run for a supported fuzzy-logic task configuration
- **THEN** it trains and evaluates its models to completion without error

#### Scenario: Composes the existing package layers
- **WHEN** the experiment's imports and construction of the model, dataset, loss, and training loop are inspected
- **THEN** it obtains each of them from the package's existing layers rather than defining its own

#### Scenario: Deterministic for a fixed seed
- **WHEN** the experiment is run twice with the same seed and configuration
- **THEN** the recorded metrics are identical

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

### Requirement: Multi-term attention architecture option

The experiment SHALL support selecting the package's multi-term attention
architecture (`multiterm`) in addition to `softmax` and `linear`, forwarding
the configured term count, term temperature, and typed gate mode (fixed,
global, or head-shared) to the attention module. The configuration SHALL
validate that the per-head query/key width is divisible by the term count.
For a multi-term variant, the final metrics SHALL record the learned per-term
coefficients per layer so the gating behavior can be inspected.

#### Scenario: Multi-term architecture can be selected
- **WHEN** the attention type `multiterm` is configured with a compatible term count, term temperature, and gate mode
- **THEN** the runner constructs a multi-term attention module for every encoder layer with those settings

#### Scenario: Incompatible term count is rejected
- **WHEN** the per-head query/key width is not divisible by the configured term count for a multi-term variant
- **THEN** configuration validation fails with an error instead of constructing the model

#### Scenario: Learned coefficients are reported
- **WHEN** a multi-term variant finishes training
- **THEN** its metrics JSON includes the per-layer, per-head, per-term attention coefficients used by the model

### Requirement: Response-token attention-code contrastive term

For models with a positive contrastive coefficient, the experiment SHALL compute
the contrastive term over a per-example representation derived from the final
encoder layer's attention, selectable among three forms: the flattened full
attention matrix, the last (response/output) token's attention row over key
positions, and the last token's attention to itself across heads. The
representation SHALL default to the last token's attention to itself across
heads. The experiment SHALL combine the selected representation's contrastive
term with the regression task loss weighted by the contrastive coefficient, and
the term identities used as positives SHALL come from the dataset.

#### Scenario: The code is the final layer's last-token attention across heads
- **WHEN** the experiment runs with its default configuration and a positive contrastive coefficient
- **THEN** the contrastive representation is the last encoder layer's last-token attention to itself, with one feature per attention head

#### Scenario: The full attention matrix can be selected
- **WHEN** the flattened-attention-matrix representation is selected
- **THEN** the contrastive representation is the last encoder layer's attention weights for the batch, flattened over heads, query positions, and key positions, with one vector per example

#### Scenario: The response-token attention row can be selected
- **WHEN** the response-token-row representation is selected
- **THEN** the contrastive representation is the last encoder layer's last-token attention over key positions, with one feature per head and key position

#### Scenario: The contrastive term is combined with the task loss
- **WHEN** a model is trained with a positive contrastive coefficient
- **THEN** its objective is the regression task loss plus the coefficient times the shared-term contrastive loss over the selected representation

#### Scenario: Term identity defines positives
- **WHEN** the contrastive loss is computed for a batch
- **THEN** examples sharing at least one term identifier from the dataset count as positives of each other

### Requirement: Reference-scale defaults and configurable training setup

The experiment SHALL default to the reference "Attention as a Hypernetwork"
fuzzy-logic setup: the `logic_4var_2term` task, 50,000 optimizer steps at batch
size 128 (6,400,000 training examples), 8 attention heads with total query/key
and value widths of 16 (2 per head), a 256-wide feed-forward block, AdamW with
selective weight decay, and a linear warmup followed by cosine decay. It SHALL
expose its task, training step budget (`max_steps`), evaluation size, batch
size, sequence length, function split fractions, model widths, learning rate,
weight decay, warmup steps, evaluation and history cadence, contrastive
coefficient, contrastive representation, temperature, positive-matching mode,
and seed as configuration rather than hard-coding them.
The positive-matching mode SHALL select how term identity defines positive pairs
(any position by default, or the same column index of the term-identifier
sequence) and SHALL be passed through to the loss for every model with a
positive contrastive coefficient and recorded among the tracked run
parameters.

#### Scenario: Defaults match the reference setup
- **WHEN** the experiment is run without overrides
- **THEN** it uses `logic_4var_2term`, a total budget of 50,000 steps at batch size 128, per-head Q/K and V widths of 2, feed-forward width 256, and the reference warmup/cosine schedule and selective weight decay

#### Scenario: Configuration is adjustable
- **WHEN** the task, training step budget, evaluation size, batch size, sequence length, function split fractions, model widths, learning rate, weight decay, warmup steps, evaluation or history cadence, contrastive coefficient, contrastive representation, temperature, positive-matching mode, or seed is supplied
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

### Requirement: Reference training budget, optimizer, and schedule

The experiment SHALL train for exactly `max_steps` optimizer steps, defaulting
to 50,000 steps with training batches streamed on the fly from the data
generator rather than pre-materialized. Training SHALL use AdamW with weight
decay applied only to parameters with at least two dimensions (biases and
LayerNorm parameters exempt) and, when scheduling is enabled, a per-optimizer-
step schedule with linear warmup from zero over `warmup_steps` followed by
cosine decay toward 0.1× the base learning rate. Evaluation and history cadence
SHALL be configurable in optimizer steps.

#### Scenario: Reference budget is streamed
- **WHEN** the experiment is run with default settings
- **THEN** it performs 50,000 optimizer steps over 128-example batches sampled on the fly, without storing all 6,400,000 examples in memory

#### Scenario: Weight decay exempts biases and normalization
- **WHEN** the optimizer is constructed for a model
- **THEN** only parameters with at least two dimensions receive weight decay and all one-dimensional parameters receive zero weight decay

#### Scenario: Per-step warmup and cosine decay
- **WHEN** training runs with scheduling enabled
- **THEN** the learning rate rises linearly from zero to the base rate over the first `warmup_steps` optimizer steps and then decays per optimizer step on a cosine curve to 0.1× the base rate

#### Scenario: Periodic evaluation is configurable
- **WHEN** `eval_every_steps` and `record_every_steps` are supplied
- **THEN** evaluation and history recording occur at those optimizer-step cadences, with best-checkpoint selection using the configured metric

### Requirement: Reported regression and contrastive metrics

The experiment SHALL report, for each model, the mean-squared error, root
mean-squared error, mean absolute error, a stable split-level R²
(`1 - SSE/SST`), and the within-±0.05 accuracy on the train, test,
in-distribution, and out-of-distribution splits, together with the contrastive
loss and the average number of positive partners. It SHALL log each run through
the package's experiment-tracking layer. The experiment SHALL treat the
mean-squared error and RMSE as the primary training-time metrics:
step-based training curves SHALL plot train and test MSE and split-level R²,
the console summary SHALL report MSE for train and test, and best-checkpoint
selection SHALL use the test MSE with lower values preferred. The within-±0.05
accuracy SHALL still be computed and recorded in the training history and the
final per-split metrics. For a model whose contrastive coefficient is not zero,
the training-curve figure SHALL additionally plot the recorded training
contrastive loss; for a model whose contrastive coefficient is zero, the figure
SHALL be unchanged and SHALL NOT contain a contrastive-loss panel.

#### Scenario: Task metrics are reported per split
- **WHEN** a model finishes training
- **THEN** mean-squared error, RMSE, mean absolute error, split-level R², and within-±0.05 accuracy are reported for the train, test, id, and ood splits

#### Scenario: R² does not blow up on low-variance sequences
- **WHEN** the evaluation computes R² for a split
- **THEN** it uses the split-level coefficient of determination `1 - SSE/SST` over all evaluated targets rather than a mean of per-example ratios

#### Scenario: Contrastive diagnostics are reported
- **WHEN** a model with a positive contrastive coefficient finishes training
- **THEN** its contrastive loss and average positive-partner count are reported alongside the task metrics

#### Scenario: Runs are tracked
- **WHEN** the experiment runs a model
- **THEN** the run and its metrics are recorded through the package's experiment-tracking layer

#### Scenario: Training curves plot MSE
- **WHEN** the per-variant training-curve figure is produced from step-based history with evaluation points
- **THEN** it plots train and test MSE (not accuracy) and split-level R² against optimizer step

#### Scenario: Training curves plot the contrastive loss for contrastive variants
- **WHEN** the per-variant training-curve figure is produced for a model whose contrastive coefficient is not zero
- **THEN** the figure additionally plots the recorded training contrastive loss against optimizer step

#### Scenario: Baseline figures have no contrastive panel
- **WHEN** the per-variant training-curve figure is produced for a model whose contrastive coefficient is zero
- **THEN** the figure shows only the task-loss (MSE) and R² panels, as before this change, with no contrastive-loss panel

#### Scenario: Checkpoint selection uses test MSE
- **WHEN** training selects the best checkpoint across periodic evaluations
- **THEN** the evaluated step with the lowest test MSE is selected

#### Scenario: Accuracy remains recorded
- **WHEN** a run's training history and final per-split metrics are written
- **THEN** the within-±0.05 accuracy values are present alongside the MSE and RMSE values

### Requirement: Per-experiment UUID result directory

Each invocation of the experiment SHALL generate a fresh UUID and create a
dedicated result directory named by that UUID under the experiment's output
directory. All artifacts of that invocation — per-variant metrics JSON,
per-variant history JSONL, per-variant training-curve figures, per-variant
post-training PCA and t-SNE figures of the final layer's response-token
attention, the fully
resolved experiment configuration, and an aggregate summary of the
invocation's results — SHALL be written inside that directory, and the
experiment SHALL print the UUID and result directory path so console output
maps to the on-disk location.

#### Scenario: Each run gets its own directory
- **WHEN** the experiment is run twice with the same configuration
- **THEN** each invocation writes its artifacts into its own distinct UUID-named directory under the output directory

#### Scenario: Artifacts land inside the run directory
- **WHEN** a run completes
- **THEN** its metrics JSON, history JSONL, figure PNG files, PCA and t-SNE figure PNG files, configuration, and summary are located inside the run's UUID-named directory

#### Scenario: The run directory is reported
- **WHEN** the experiment finishes an invocation
- **THEN** the printed summary identifies the UUID or result directory for that invocation

#### Scenario: The configuration is persisted
- **WHEN** an invocation starts
- **THEN** the fully resolved experiment configuration — including defaults filled in for unset optional fields — is written as JSON inside the invocation's result directory

#### Scenario: The results are summarized
- **WHEN** an invocation completes all its variants
- **THEN** an aggregate summary collecting each variant's name and final metrics is written as JSON inside the invocation's result directory

### Requirement: Post-training attention PCA visualization

For each trained variant, the experiment SHALL sample a configurable number of
held-out examples after training and the best checkpoint has been reloaded,
run the model with attention returned, and derive one feature vector per
example from the final encoder layer's response-token attention over key
positions across heads. From those features it SHALL produce two figures: a
two-dimensional principal-component projection from the package's analytics
layer, rendered as a scatter with two panels — the points colored by each
example's first term identifier in one panel and by its second term identifier
in the other — and a two-dimensional t-SNE embedding with a fixed random seed,
rendered as a scatter with three panels colored by the target label, the first
term identifier, and the second term identifier. Both figures SHALL be saved
inside the invocation's result directory and logged through the package's
experiment-tracking layer when tracking is enabled. The number of sampled
examples SHALL be configurable, and setting it to zero SHALL skip the
visualizations entirely.

#### Scenario: PCA and t-SNE figures are produced per variant
- **WHEN** a variant finishes training with a positive sample count configured
- **THEN** a PCA scatter figure and a t-SNE scatter figure of that variant's final-layer response-token attention are saved in the invocation's result directory

#### Scenario: The PCA panels are colored by term identity
- **WHEN** the PCA figure is rendered
- **THEN** one panel colors the points by each example's first term identifier and the other by its second term identifier

#### Scenario: The t-SNE panels are colored by target and terms
- **WHEN** the t-SNE figure is rendered
- **THEN** one panel colors the points by each example's target label, one by its first term identifier, and one by its second term identifier

#### Scenario: The PCA projection is deterministic
- **WHEN** the same trained model, seed, and sample count produce the visualization twice
- **THEN** the projected coordinates are identical

#### Scenario: The t-SNE embedding is reproducible
- **WHEN** the same trained model, seed, and sample count produce the visualization twice
- **THEN** the t-SNE embedding uses the fixed random seed and yields identical coordinates

#### Scenario: The sample count is configurable
- **WHEN** a sample count is supplied
- **THEN** the visualizations use exactly that many sampled examples

#### Scenario: Zero sample count disables the visualizations
- **WHEN** the sample count is set to zero
- **THEN** no PCA or t-SNE figure is produced and the run completes normally

#### Scenario: The figures are tracked
- **WHEN** tracking is enabled and figures are produced
- **THEN** the figure files are logged as artifacts of the variant's run