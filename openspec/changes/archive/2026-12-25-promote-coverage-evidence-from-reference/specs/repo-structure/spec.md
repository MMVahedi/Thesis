# Spec Delta

## MODIFIED Requirements

### Requirement: Imported research reference snapshot
The repository SHALL contain a one-time, verbatim copy of the tracked content of the older `compositional-generalization` repository (source revision `6e71db6`): code and sample data under `references/compositional-generalization/`, ideas and meeting notes under `notes/ideas/` and `notes/sessions/`, and paper summaries under `papers/summaries/`. The reference area SHALL include a provenance/index document recording the source repository, source revision, import date, and historical-reference status. The provenance/index document SHALL also record a review disposition for the old coverage material, identifying which reviewed capabilities were promoted to active `compgen` locations and which legacy coverage or task-vector pieces remain archived historical reference and are not promoted. The snapshot SHALL NOT include `.git/`, caches, generated artifacts, or populated credential files. Active package code, dependency manifests, and the runtime environment SHALL NOT depend on reference material.

#### Scenario: Verbatim snapshot with provenance
- **WHEN** `references/compositional-generalization/` is inspected
- **THEN** the old code tree and `dataset/demos.json` are present, their file contents are preserved from the source revision apart from relocation/renaming for provenance, and the provenance document records the source repository and revision and marks the material as historical reference

#### Scenario: Imported notes and paper summaries are searchable in active directories
- **WHEN** `notes/ideas/`, `notes/sessions/`, and `papers/summaries/` are inspected
- **THEN** every old ideas file, session file, and paper-summary topic file is present with its source content preserved

#### Scenario: Reference material is isolated from active runtime
- **WHEN** the active dependency manifest and `compgen/` imports are inspected
- **THEN** no dependency or active import is added for the reference snapshot, and the reference code is not invoked by active package code

#### Scenario: No nested repository or credentials copied
- **WHEN** the imported reference area is inspected
- **THEN** it contains no nested `.git/` directory and no populated `.env` or credential file from the old repository

#### Scenario: Old coverage material review disposition is recorded
- **WHEN** `references/compositional-generalization/README.md` is inspected after the coverage evidence promotion
- **THEN** it records the review disposition of the old coverage files, identifying the promoted coverage-evidence capability and its active `compgen` locations, and marking legacy special-case coverage, old two-hop generators, and task-vector experiment files as archived historical reference that were considered but not promoted
