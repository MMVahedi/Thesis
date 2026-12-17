# Spec Delta

## ADDED Requirements

### Requirement: Step-based training entry point

The training layer SHALL provide a step-based training entry point alongside the
epoch-based loop for long-running experiments specified by a maximum number of
optimizer steps. It SHALL share the existing conventions: caller-supplied step
function returning loss and metrics, optimizer/scheduler/device/seed/gradient-
clipping configuration, run recording through the tracking layer, and support for a
caller-supplied evaluation function and named evaluation sets.

#### Scenario: Training stops at the configured step limit
- **WHEN** step-based training is called with a maximum step count over a data
  source that can cycle or stream batches
- **THEN** it performs exactly that many optimizer steps and returns the recorded
  history and step count

#### Scenario: Step-based runs are tracked
- **WHEN** step-based training runs with tracking enabled
- **THEN** parameters, step-indexed training/evaluation metrics, and the final or
  best model are recorded through the package's tracking layer

#### Scenario: Fixed seed reproduces results
- **WHEN** step-based training is run twice with the same seed, configuration, and
  data order
- **THEN** the recorded training metrics are identical

### Requirement: Mid-run evaluation and checkpoint cadence

Step-based training SHALL support periodic evaluation and checkpointing at
configurable step intervals, including a dense early checkpoint schedule bounded by
a step limit, and SHALL save checkpoints containing the model state and, when
requested, optimizer and scheduler state. It SHALL emit the live progress and final
metrics needed to map each checkpoint to its recorded evaluation results.

#### Scenario: Evaluation occurs at each configured interval
- **WHEN** step-based training is configured to evaluate every N steps
- **THEN** evaluation metrics are computed and recorded at steps that are multiples
  of N, labelled with their step

#### Scenario: Dense early checkpoints are written
- **WHEN** a dense checkpoint interval and dense upper step limit are configured
- **THEN** checkpoints are written at every dense interval up to the limit, and
  regular checkpoints continue at the regular interval thereafter

#### Scenario: Checkpoint contains restorable state
- **WHEN** a checkpoint is saved with optimizer and scheduler state requested
- **THEN** the saved checkpoint can be loaded to restore the model and training
  progress
