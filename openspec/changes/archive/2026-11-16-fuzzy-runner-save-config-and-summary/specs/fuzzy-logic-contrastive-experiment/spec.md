# Spec Delta

## MODIFIED Requirements

### Requirement: Per-experiment UUID result directory

Each invocation of the experiment SHALL generate a fresh UUID and create a
dedicated result directory named by that UUID under the experiment's output
directory. All artifacts of that invocation — per-variant metrics JSON,
per-variant history JSONL, per-variant training-curve figures, the fully
resolved experiment configuration, and an aggregate summary of the
invocation's results — SHALL be written inside that directory, and the
experiment SHALL print the UUID and result directory path so console output
maps to the on-disk location.

#### Scenario: Each run gets its own directory
- **WHEN** the experiment is run twice with the same configuration
- **THEN** each invocation writes its artifacts into its own distinct UUID-named directory under the output directory

#### Scenario: Artifacts land inside the run directory
- **WHEN** a run completes
- **THEN** its metrics JSON, history JSONL, figure PNG files, configuration, and summary are located inside the run's UUID-named directory

#### Scenario: The run directory is reported
- **WHEN** the experiment finishes an invocation
- **THEN** the printed summary identifies the UUID or result directory for that invocation

#### Scenario: The configuration is persisted
- **WHEN** an invocation starts
- **THEN** the fully resolved experiment configuration — including defaults filled in for unset optional fields — is written as JSON inside the invocation's result directory

#### Scenario: The results are summarized
- **WHEN** an invocation completes all its variants
- **THEN** an aggregate summary collecting each variant's name and final metrics is written as JSON inside the invocation's result directory
