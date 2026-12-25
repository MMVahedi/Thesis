# repo-structure Specification

## Purpose

Defines the organizing contract of the thesis workspace: one code package, a predictable place for every kind of content, self-contained experiments, and docs that match reality — so future research changes land in a navigable repo instead of accumulating at the root.

## Requirements

### Requirement: Single top-level code package
All active runnable library code (attention models, embeddings, tasks, dataset generators, torch datasets, losses, and runnable experiment entry points) SHALL live under exactly one top-level Python package. Within that package, the isolated experiment archives SHALL live under `experiments/` (`compgen/experiments/`) and SHALL NOT import the enclosing package, while runnable experiment entry points that compose the package SHALL live under `runners/` (`compgen/runners/`). Historical reference snapshots under `references/` SHALL NOT be part of the active Python package and SHALL NOT be imported by active code. The repository root SHALL NOT contain top-level `models/`, `datasets/`, `losses/`, `experiments/`, or `runners/` code directories. As a result, running Python from the repository root SHALL NOT shadow any identically named installed third-party package (notably HuggingFace `datasets`).

#### Scenario: Root run resolves third-party datasets
- **WHEN** a process is started from the repository root and `import datasets` executes in an environment where HuggingFace `datasets` is installed
- **THEN** the installed HuggingFace package is imported, not any local code

#### Scenario: All library modules reachable through the package
- **WHEN** every public module formerly under `models/` and `datasets/` is imported via the new package prefix (e.g. `compgen.models.attentions.softmax`, `compgen.datasets.generators.match3`) from the repository root
- **THEN** all imports succeed without a top-level `models/` or `datasets/` directory existing at the root

#### Scenario: Experiments relocated under the package
- **WHEN** the repository root is listed after the reorganization
- **THEN** no `experiments/` directory exists at the root, the retained experiment is found at `compgen/experiments/fuzzy_logic_attention_contrastive_pytorch/`, and no JAX experiment directory exists

#### Scenario: Package-composing runners have a defined home
- **WHEN** the repository is inspected for runnable experiment entry points that import the enclosing package
- **THEN** each such entry point is found under `compgen/runners/`, and no entry point that imports the enclosing package lives under `compgen/experiments/`

#### Scenario: Reference snapshot is excluded from the active package
- **WHEN** historical Python files exist under `references/`
- **THEN** active runnable code remains under `compgen/`, no active code imports `references/`, and the snapshot is not required to follow the active package-prefix convention

### Requirement: Import discipline
Active Python files, notebooks, and usage documentation SHALL import local active code exclusively through the top-level package prefix (`compgen.*`); no old-style active top-level imports (`from models...`, `from datasets...`) or references describing them SHALL remain in active code or documentation. Frozen historical snapshots under `references/` MAY retain their original import statements verbatim and SHALL NOT be treated as active import examples.

#### Scenario: No stale imports in code
- **WHEN** active `.py` and `.ipynb` files outside `references/` are searched for `from models.` or `from datasets.` patterns
- **THEN** zero matches are found

#### Scenario: Notebooks run against the new package
- **WHEN** each notebook's code cells are extracted and compiled, and their import statements are executed from the repository root
- **THEN** compilation succeeds and imports resolve to modules under the new package

#### Scenario: Reference snapshot preserves historical imports
- **WHEN** Python files inside `references/compositional-generalization/` are inspected
- **THEN** their original flat imports are allowed to remain as historical content, and active code and documentation do not import from or reference those paths as active modules

### Requirement: Content placement by kind
Repository content SHALL be organized by kind at fixed locations: active runnable code under the single code package `compgen/`, research notes under `notes/`, thesis-authored documents (proposal and thesis drafts) under `documents/`, literature (paper summaries, metadata, and PDFs) under `papers/`, slide decks under `presentations/`, and historical reference snapshots under `references/`. Imported ideas and meeting notes SHALL live under `notes/ideas/` and `notes/sessions/`, and imported paper summaries SHALL live under `papers/summaries/`. The repository root SHALL contain only workspace-level files (agent instructions, README, dotfiles/config) plus the fixed content directories `compgen/`, `notes/`, `documents/`, `papers/`, `presentations/`, and `references/`.

#### Scenario: Root contains no loose content files
- **WHEN** the repository root is listed
- **THEN** no `.md` research notes or standalone `.pdf` documents appear outside `notes/`, `documents/`, `papers/`, and `presentations/`, and historical code/data appears only under `references/`

#### Scenario: Kind directories hold only their kind
- **WHEN** each of `notes/`, `documents/`, `papers/`, `presentations/`, and `references/` is listed
- **THEN** notes contain markdown notes, documents contain thesis-authored PDFs, papers contain literature, presentations contain slides, and references contain frozen historical material

#### Scenario: Imported note and paper summaries use defined locations
- **WHEN** the imported `compositional-generalization` material is inspected
- **THEN** old ideas files are under `notes/ideas/`, old sessions files are under `notes/sessions/`, old paper-summary topic folders are under `papers/summaries/`, and old code and sample data are under `references/compositional-generalization/`

### Requirement: Retained experiment stays self-contained
The retained experiment directory under `compgen/experiments/` SHALL stand alone: it MUST NOT import from the enclosing package or any root code, so it remains portable on its own. Uploadable archives (`.zip`) SHALL NOT be committed; where an archive is still produced, it SHALL be reproducible on demand from the experiment directory via the documented build command and SHALL not depend on code outside that directory.

#### Scenario: Experiment isolation preserved
- **WHEN** all `.py` files and notebooks under `compgen/experiments/` are searched for imports of the enclosing package or of root `models`/`datasets`/`losses`
- **THEN** zero matches are found

#### Scenario: No committed upload archives
- **WHEN** tracked files are listed (`git ls-files`) and searched for `.zip` entries
- **THEN** zero upload archives are tracked

#### Scenario: Retained experiment files are a self-contained analysis archive
- **WHEN** the retained `.py` files in the PyTorch experiment directory are inspected
- **THEN** they contain only self-contained analysis/plotting code, and the removed model, data, loss, training, self-test, and notebook-generation modules are absent

### Requirement: Documentation matches the layout
`AGENTS.md` and the root `README.md` SHALL accurately describe the actual repository layout, import style, and data flow, including the `references/` historical snapshot area and imported note/paper locations; every path they document SHALL exist, and no stale active references (such as pointing at `dataset/generators/match3.py`, referencing the removed JAX experiment, or misattributing file locations) SHALL remain.

#### Scenario: Documented paths exist
- **WHEN** every repository-relative path mentioned in `AGENTS.md` and `README.md` is checked against the filesystem
- **THEN** each path exists in the documented form

#### Scenario: Stale module references eliminated
- **WHEN** active docstrings and documentation are searched for the outdated `dataset/generators/` path and for imports not matching the new package prefix
- **THEN** zero stale active references remain, and the formerly misattributed docstring points at the module's real location

#### Scenario: Removed experiment is not referenced
- **WHEN** `AGENTS.md`, the root `README.md`, and the retained experiment documentation are searched for references to the removed JAX experiment or its files
- **THEN** no such references remain

#### Scenario: Reference snapshot is documented
- **WHEN** `AGENTS.md` and `README.md` are inspected after the import
- **THEN** both identify `references/compositional-generalization/` as historical reference material and document the imported note and paper-summary locations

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

### Requirement: Generated artifacts stay untracked
Generated datasets, training artifacts, experiment-tracking run output, and build outputs SHALL remain untracked: `.gitignore` SHALL cover `data/`, `*.jsonl`, `*.zip`, logs, checkpoints, model binaries, and the MLflow local run output (`mlflow.db` and the `mlartifacts/` directory), and no change SHALL bring any generated artifact under version control.

#### Scenario: Ignore rules cover all artifact locations
- **WHEN** `.gitignore` is inspected
- **THEN** it matches every artifact pattern previously documented (including `data/` and `*.zip`) plus the MLflow local run output `mlflow.db` and `mlartifacts/`, and `git status` reports no generated dataset, checkpoint, archive, or tracking-run files as untracked work
