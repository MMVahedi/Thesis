# Spec Delta

## MODIFIED Requirements

### Requirement: Reported regression and contrastive metrics

The experiment SHALL report, for each model, the mean-squared error, mean
absolute error, the reference per-example R², and the within-±0.05 accuracy, on
the train, test, in-distribution, and out-of-distribution splits, together with
the contrastive loss and the average number of positive partners. It SHALL log
each run through the package's experiment-tracking layer. The experiment SHALL
treat the mean-squared error as the primary training-time metric: per-epoch
training curves SHALL plot train and test MSE, the per-epoch console summary
SHALL report MSE for train and test, and best-checkpoint selection SHALL use
the test MSE with lower values preferred. The within-±0.05 accuracy SHALL still
be computed and recorded in the per-epoch history and the final per-split
metrics.

#### Scenario: Task metrics are reported per split
- **WHEN** a model finishes training
- **THEN** mean-squared error, mean absolute error, R², and within-±0.05 accuracy are reported for the train, test, id, and ood splits

#### Scenario: Contrastive diagnostics are reported
- **WHEN** a model with a positive contrastive coefficient finishes training
- **THEN** its contrastive loss and average positive-partner count are reported alongside the task metrics

#### Scenario: Runs are tracked
- **WHEN** the experiment runs a model
- **THEN** the run and its metrics are recorded through the package's experiment-tracking layer

#### Scenario: Training curves plot MSE
- **WHEN** the per-variant training-curve figure is produced for a run of two or more epochs
- **THEN** it plots per-epoch train and test MSE (not accuracy) as the primary loss curves

#### Scenario: Checkpoint selection uses test MSE
- **WHEN** training selects the best checkpoint over multiple epochs
- **THEN** the epoch with the lowest test MSE is selected

#### Scenario: Accuracy remains recorded
- **WHEN** a run's per-epoch history and final per-split metrics are written
- **THEN** the within-±0.05 accuracy values are present alongside the MSE values

## ADDED Requirements

### Requirement: Per-experiment UUID result directory

Each invocation of the experiment SHALL generate a fresh UUID and create a
dedicated result directory named by that UUID under the experiment's output
directory. All artifacts of that invocation — per-variant metrics JSON,
per-variant history JSONL, and per-variant training-curve figures — SHALL be
written inside that directory, and the experiment SHALL print the UUID and
result directory path so console output maps to the on-disk location.

#### Scenario: Each run gets its own directory
- **WHEN** the experiment is run twice with the same configuration
- **THEN** each invocation writes its artifacts into its own distinct UUID-named directory under the output directory

#### Scenario: Artifacts land inside the run directory
- **WHEN** a run completes
- **THEN** its metrics JSON, history JSONL, and figure PNG files are located inside the run's UUID-named directory

#### Scenario: The run directory is reported
- **WHEN** the experiment finishes an invocation
- **THEN** the printed summary identifies the UUID or result directory for that invocation
