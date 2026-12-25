# Proposal

## Why

The older `../compositional-generalization` repository contains a year of research experience that is not represented in this workspace: a task-vector experiment, earlier coverage implementations, Persian idea and session notes, 77 paper summaries, and sample data. Keeping that material only in a separate repository makes it hard to search and reuse alongside current work. Copying it into this repository without a clear reference area would mix historical material with active code and break the repository's package and import discipline.

The goal is one searchable source of research experience, while keeping imported material clearly historical and non-active until a piece is deliberately promoted.

## What Changes

- Copy the tracked content of `../compositional-generalization` (source commit `6e71db6`) into this repository, excluding `.git/`, ignored files, caches, and secrets.
- Place the old repository's `code/` tree and `dataset/demos.json` under `references/compositional-generalization/`, preserving their internal directory structure and contents verbatim, with a provenance/index README marking the snapshot as historical reference.
- Place the old `ideas/*.md` files under `notes/ideas/` and the old `sessions/*.md` files under `notes/sessions/`, preserving filenames and source text.
- Place the old `papers/<topic>/papers.md` summaries under `papers/summaries/<topic>/papers.md`, preserving topic organization and content.
- Update `README.md` and `AGENTS.md` to point to the reference snapshot and imported notes/papers, and state that reference code is not part of `compgen` or the active environment.
- Amend the `repo-structure` contract to allow a top-level `references/` area for historical snapshots and to scope package/import rules to active code rather than frozen reference code.
- Leave `compgen/`, dependencies, runtime environment, active notes/papers, and the old repository untouched; no refactoring, integration, or Git history merge.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `repo-structure`: content placement adds the `references/` historical snapshot area and defines where imported notes/paper summaries live; package/import rules explicitly exclude frozen reference snapshots; documentation requirements cover the new areas.

## Impact

- New content: `references/compositional-generalization/`, `notes/ideas/`, `notes/sessions/`, and `papers/summaries/`.
- Documentation: `README.md`, `AGENTS.md`.
- Planning contract: `openspec/specs/repo-structure/spec.md` via delta spec.
- No changes to runnable `compgen/` code, Python/ML dependencies, active experiments, existing notes or paper PDFs, or git history.
