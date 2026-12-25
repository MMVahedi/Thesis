# Design

## Context

The older repository at `../compositional-generalization` (clean `master` at commit `6e71db6`, 57 tracked files) holds research material that is useful as a searchable reference but is not part of the active `compgen` package. It contains standalone code with flat imports, Persian idea/session notes, 77 paper-summary entries organized by topic, sample country-capital data, and its own old dependency files.

The current repository already defines active code and kind directories in `openspec/specs/repo-structure/spec.md`. The import must therefore keep active code/dependencies untouched while giving historical material a clear, stable home.

## Goals / Non-Goals

**Goals:**
- Copy all tracked old-repository content that carries research value into one searchable repository.
- Organize by kind: code/sample data in a dedicated reference area, ideas/sessions in `notes/`, paper summaries in `papers/`.
- Preserve source files and provenance without rewriting or integrating old code.
- Make the new layout discoverable from `README.md` and `AGENTS.md` and consistent with the `repo-structure` spec.

**Non-Goals:**
- Refactoring old code into `compgen/` runners or package modules.
- Merging Git histories or creating a nested repository/submodule.
- Translating or editing Persian notes, adding Obsidian frontmatter, or deduplicating paper summaries against existing PDFs/tracking sheet.
- Adding `transformers`, `networkx`, `openai`, or other old-repository dependencies.
- Runtime testing or executing the imported code.

## Decisions

### 1. Plain verbatim copy, not Git subtree or history merge
Use a normal file copy of tracked content from `../compositional-generalization` at `6e71db6`. Exclude `.git/` and repository hygiene metadata (`.gitignore`); ignored files/caches are already absent from the tracked tree. No submodule, subtree, or unrelated-history merge.

**Rationale:** The goal is reference storage, not active development or history integration. A plain copy avoids nested-repository confusion and leaves the old repo untouched. Provenance is recorded in a reference README instead.

### 2. Path mapping

| Old repo content | New location |
|---|---|
| `code/` (including old `requirements.txt`, config, Docker/env files, `.env.example`, Python packages) | `references/compositional-generalization/code/` |
| `dataset/demos.json` | `references/compositional-generalization/dataset/demos.json` |
| Root `README.md` | `references/compositional-generalization/ORIGINAL_README.md` |
| New provenance/index | `references/compositional-generalization/README.md` |
| `ideas/*.md` | `notes/ideas/*.md` |
| `sessions/*.md` | `notes/sessions/*.md` |
| `papers/<topic>/papers.md` | `papers/summaries/<topic>/papers.md` |

All imported files keep their original names and bytes/content; only paths change. Empty placeholder files (for example `ideas/benchmark.md` and `papers/benchmark & dataset/papers.md`) are copied as-is to keep the snapshot complete. `.env.example` is a placeholder and safe to preserve; no populated `.env` exists in the tracked tree.

**Rationale:** A single named reference namespace avoids collisions and avoids root-level `dataset`/`papers` trees shadowing or confusing active locations. Keeping `ideas/` and `sessions/` as subdirectories of `notes/` preserves their grouping while making them part of the searchable notes area. Preserving topic folders under `papers/summaries/` keeps the literature organization intact without mixing with the existing PDF collection.

### 3. Reference README is the provenance and navigation entry point
Add `references/compositional-generalization/README.md` recording:
- source repository and commit `6e71db6`, import date;
- status: historical reference only, not active package code and not runnable from the repo root without old dependencies;
- folder map and pointers to relocated notes/papers;
- note that the old tree's flat imports are intentionally preserved and that promotion requires a deliberate later refactor.

The original old root README is retained as `ORIGINAL_README.md` rather than overwritten.

### 4. No edits to imported note/paper content
Do not translate stories, add YAML frontmatter, or alter paper-summary formatting during import. The imported content remains a faithful record; any future promotion into active Obsidian notes or literature workflow can normalize formatting deliberately.

**Rationale:** Fidelity and provenance matter more than immediate house style for a reference archive; user confirmed structure need not fully match active conventions. Directory separation makes its historical status clear.

### 5. Update active docs and the repo-structure contract
Update `README.md` and `AGENTS.md` layout sections to mention `references/compositional-generalization/`, `notes/ideas/`, `notes/sessions/`, and `papers/summaries/`, with the non-active status stated. Update `openspec/specs/repo-structure/spec.md` through this change's delta spec so the package/import rules explicitly exempt frozen reference snapshots and content placement includes `references/`.

**Rationale:** The existing `repo-structure` contract says all code lives under `compgen/` and old-style top-level imports must not remain anywhere. Without explicit scoping, a verbatim reference snapshot would contradict the documented contract. The spec delta resolves that rather than leaving the repository in conflict with its own spec.

## Risks / Trade-offs

- **[Old flat imports in reference code could be mistaken for active code]** -> Keep it under a clearly named `references/` directory with a provenance README and spec exemption; do not add it to `compgen` or active docs' runnable commands.
- **[Old dependency files might suggest installing old requirements]** -> Preserve them only as snapshot content inside the reference tree; active `requirements.txt` and docs unchanged.
- **[Imported notes lack Obsidian frontmatter / are Persian]** -> Accepted for this reference import; they remain searchable files, and promotion to active notes can add frontmatter/translation later.
- **[Paper summaries duplicate themes already present in `papers/` PDFs and tracking sheet]** -> Deliberately no deduplication in this change; keeping them intact preserves the old collection and avoids destructive merging without a content audit.
- **[New top-level `references/` directory changes layout contract]** -> Update `README.md`, `AGENTS.md`, and the `repo-structure` delta spec in the same change.
- **[Paths with spaces (`benchmark & dataset`) or empty files]** -> Preserve names/content and quote paths during copy; empty files are copied to keep the snapshot faithful.

## Migration Plan

1. Copy the mapped source files into the new locations, verifying no nested `.git/` or ignored artifacts are included.
2. Add `references/compositional-generalization/README.md` provenance/index and preserve the old README as `ORIGINAL_README.md`.
3. Update `README.md` and `AGENTS.md` layout sections.
4. Verify content counts/byte-for-byte equivalence where relocation keeps names (or verify with checksums/diff for relocated files), and confirm `compgen/`, `requirements.txt`, and existing notes/papers are unchanged.
5. Rollback is a normal revert/removal of the added imported directories and docs changes; the source repository remains unchanged.
