# Compositional-Generalization Historical Reference

This directory is a **frozen, non-active reference snapshot** imported from the older
`compositional-generalization` repository.

- **Source repository:** `../compositional-generalization`
  (`git@github.com:MMVahedi/compositional-generalization.git`)
- **Source revision:** `6e71db6`
- **Import date:** 2026-12-25
- **Status:** Historical reference only. This material is NOT part of the active
  `compgen` package, is not imported by active code, and is not covered by the
  root runtime environment or dependency manifest.

## Folder map

| Path | Contents |
|---|---|
| `code/` | Old standalone experiment and coverage code, including its original dependencies (`requirements.txt`, `environment.yml`, `Dockerfile`), config, and `.env.example` placeholder |
| `dataset/demos.json` | Old sample dataset (77 country -> capital examples) |
| `ORIGINAL_README.md` | Original old-repository root README |
| `notes/ideas/` | Old `ideas/*.md` research idea notes (relocated into `notes/`) |
| `notes/sessions/` | Old `sessions/*.md` dated meeting/session notes (relocated into `notes/`) |
| `papers/summaries/` | Old `papers/<topic>/papers.md` paper-summary collections (relocated into `papers/`) |

The imported code keeps its original flat imports and directory layout (`dataset/`,
`task_vector/`, etc.). Those imports are intentionally preserved as historical
content; they are not valid active imports for `compgen` modules.

## Promotion note

Material here is a reference, not an active implementation. To use a piece in the
active project, promote it deliberately: copy/refactor the needed code into the
appropriate `compgen/` layer (with `compgen.*` imports and current dependencies),
normalize notes into `notes/` with the current frontmatter convention, or merge
paper summaries into the active literature workflow. Do not import or execute this
snapshot directly from the repository root.
