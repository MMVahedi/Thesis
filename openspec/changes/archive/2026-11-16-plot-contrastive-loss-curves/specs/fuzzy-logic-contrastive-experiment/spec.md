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
metrics. For a model whose contrastive coefficient is not zero, the per-epoch
training-curve figure SHALL additionally plot the per-epoch mean training
contrastive loss recorded in the epoch history; for a model whose contrastive
coefficient is zero, the figure SHALL be unchanged and SHALL NOT contain a
contrastive-loss panel.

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

#### Scenario: Training curves plot the contrastive loss for contrastive variants
- **WHEN** the per-variant training-curve figure is produced for a model whose contrastive coefficient is not zero
- **THEN** the figure additionally plots the per-epoch mean training contrastive loss alongside the MSE and R² curves

#### Scenario: Baseline figures have no contrastive panel
- **WHEN** the per-variant training-curve figure is produced for a model whose contrastive coefficient is zero
- **THEN** the figure shows only the task-loss (MSE) and R² panels, as before this change, with no contrastive-loss panel

#### Scenario: Checkpoint selection uses test MSE
- **WHEN** training selects the best checkpoint over multiple epochs
- **THEN** the epoch with the lowest test MSE is selected

#### Scenario: Accuracy remains recorded
- **WHEN** a run's per-epoch history and final per-split metrics are written
- **THEN** the within-±0.05 accuracy values are present alongside the MSE values
