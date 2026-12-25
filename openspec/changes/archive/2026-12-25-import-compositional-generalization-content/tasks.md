# Tasks

## 1. Import historical code and sample data

- [x] 1.1 Create `references/compositional-generalization/` and copy the old repository's tracked `code/` tree and `dataset/demos.json` verbatim into `references/compositional-generalization/code/` and `references/compositional-generalization/dataset/demos.json`; verify with `diff -qr` against the old paths and confirm no `.git/`, `__pycache__/`, ignored files, or populated `.env` file was copied.
- [x] 1.2 Add `references/compositional-generalization/README.md` with provenance (source repo path, revision `6e71db6`, import date, historical/non-active status, folder map, promotion note), and move the old root `README.md` content to `references/compositional-generalization/ORIGINAL_README.md`; verify both files exist and contain the required provenance/index information.

## 2. Import research notes and paper summaries

- [x] 2.1 Copy `../compositional-generalization/ideas/*.md` into `notes/ideas/` and `../compositional-generalization/sessions/*.md` into `notes/sessions/`, preserving filenames and bytes including empty placeholder files; verify the file lists and checksums/content match the source files.
- [x] 2.2 Copy `../compositional-generalization/papers/<topic>/papers.md` into `papers/summaries/<topic>/papers.md`, preserving every topic folder and file including the empty `benchmark & dataset` entry; verify every destination file exists and matches its source file.

## 3. Document the new layout and verify isolation

- [x] 3.1 Update the layout sections of `README.md` and `AGENTS.md` to document `references/compositional-generalization/`, `notes/ideas/`, `notes/sessions/`, and `papers/summaries/`, including that the reference snapshot is historical/non-active and not part of `compgen`; verify every path mentioned in the edited sections exists on disk.
- [x] 3.2 Run integration checks: search active `compgen/` code and active documentation for references/imports of `references/compositional-generalization/`, confirm `requirements.txt` and active `notes/` and `papers/` files are unchanged, confirm the old repository is untouched, and validate the change artifacts with `openspec validate "import-compositional-generalization-content" --strict`.
