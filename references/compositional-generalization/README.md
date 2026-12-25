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

## Coverage and task-vector review disposition

Reviewed 2026-12-25. The old coverage material is dispositioned as follows;
no file in this reference snapshot is imported by active code or listed in the
root runtime requirements.

| Old reference material | Disposition | Active status / reason |
|---|---|---|
| `code/coverage/compute_k_coverage_with_evidence.py` | **promoted** (concept) | The equivalence-evidence/witness concept was promoted to `CoverageEvidence` and `compute_coverage_evidence` in `compgen/datasets/coverage.py`, and optionally emitted as `coverage_evidence.json` by the `--coverage-evidence` flag of `compgen/runners/llm_icl_coverage/`. The old networkx/JSON script remains archived. |
| `code/coverage/find_max_k_equivalence.py` | **promoted** (concept) | The max-k equivalence/witness diagnostic is covered by the canonical evidence records in `compgen/datasets/coverage.py`; the old standalone demo/CLI remains archived. |
| `code/coverage/determina_coverage.py` | **superseded** | The general graph, equivalence-class, and k-sweep concepts are already covered by the active task-agnostic `compgen/datasets/coverage.py` implementation; the old networkx script remains archived. |
| `code/coverage/simple/determine_coverage.py` | **archived / not promoted** | Legacy pair-only two-hop coverage degree and widest-path metric; narrower than general task-agnostic k-coverage and retained as historical reference only. |
| `code/coverage/twohop.py` | **archived / not promoted** | Legacy coverage-type two-hop dataset generator (numpy/tqdm/multiprocessing/`all_data.json`); active controlled task generation is `compgen/datasets/generators/icl_composition.py`. |
| `code/coverage/simple/twohop.py` | **archived / not promoted** | Earlier special-case two-hop dataset generator; not part of active task generation. |
| `code/coverage/__init__.py`, `code/coverage/simple/__init__.py` | **archived / not promoted** | Old package placeholders only. |
| `code/function/twohop.py` | **archived / not promoted** | Legacy task-vector two-hop function helper. |
| `code/task_vector/` | **archived / not promoted** | Old PyTorch/Transformers task-vector extraction/injection experiment; separate research branch, not active code or dependencies. |
| `code/dataset/`, `code/icl/`, `code/evaluation/`, `code/experiment/`, `code/main.py` | **archived / not promoted** | Legacy task-vector prompt, dataset, evaluation, and experiment glue retained as historical reference only. |

## Promotion note

Material here is a reference, not an active implementation. To use a piece in the
active project, promote it deliberately: copy/refactor the needed code into the
appropriate `compgen/` layer (with `compgen.*` imports and current dependencies),
normalize notes into `notes/` with the current frontmatter convention, or merge
paper summaries into the active literature workflow. Do not import or execute this
snapshot directly from the repository root.
