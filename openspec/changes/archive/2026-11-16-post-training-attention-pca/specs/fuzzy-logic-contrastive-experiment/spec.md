# Spec Delta

## MODIFIED Requirements

### Requirement: Per-experiment UUID result directory

Each invocation of the experiment SHALL generate a fresh UUID and create a
dedicated result directory named by that UUID under the experiment's output
directory. All artifacts of that invocation — per-variant metrics JSON,
per-variant history JSONL, per-variant training-curve figures, per-variant
post-training PCA and t-SNE figures of the final layer's response-token attention, the
fully resolved experiment configuration, and an aggregate summary of the
invocation's results — SHALL be written inside that directory, and the
experiment SHALL print the UUID and result directory path so console output
maps to the on-disk location.

#### Scenario: Each run gets its own directory
- **WHEN** the experiment is run twice with the the same configuration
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

## ADDED Requirements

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
