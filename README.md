# Thesis Workspace

Research on **compositional generalization in Transformers through structured attention**: can changing what the attention score computes — or what it is encouraged to represent — make small Transformers recombine learned constituents into unseen compositions?

Two core prongs and a new in-context LLM branch share one library, `compgen/`:

| Prong | Idea | Where |
|---|---|---|
| **Contrastive regularization** | Tasks sharing a fuzzy-logic constituent term get pulled together at the final-layer attention representation (shared-term InfoNCE on the query token's per-head attention probabilities) | `compgen/losses/`, `compgen/models/tasks/fuzzy_logic.py`, `compgen/experiments/fuzzy_logic_attention_contrastive_pytorch/` |
| **Structured attention** | Attention mixers beyond plain bilinear scoring — softmax, linear, and budget-neutral multi-term Q/K mixers plus retained high-order variants (Strassen, triangular, third-order) — evaluated on the Match3 task | `compgen/models/attentions/`, `notebooks/` |
| **In-context (LLM) coverage** | Coverage-controlled synthetic in-context tasks testing whether the coverage boundary (k-coverage / k-cutoff) predicts compositional generalization of frozen LLMs through an OpenAI-compatible chat endpoint | `compgen/datasets/coverage.py`, `compgen/datasets/generators/icl_composition.py`, `compgen/runners/llm_icl_coverage/` |

## Layout

| Path | Contents |
|---|---|
| `compgen/models/` | Attention architectures (`attentions/` — `softmax`, `linear`, and `multiterm` mixers plus retained high-order variants (`strassen`, `triangular`, `third_order`), all sharing `base.py` with a configurable head count, independently configurable QK/V head dimensions, and projection weights left at PyTorch's default initialization (the task model initializes the whole model); `MultiTermAttention` implements the budget-neutral multi-term Q/K split with `num_terms`, `term_temperature`, and typed `TermGating` (`FIXED`/`GLOBAL`/`HEAD`) configuration; callers may still instantiate the concrete classes directly; a model's architecture is selected by a typed `AttentionArchitecture` enum (never a raw string; `MULTITERM` selects the multi-term architecture) through the config-driven factory, with sequence-composable architectures accepting an optional additive `score_bias`), task-agnostic scaffolding (`encoder.py` consuming caller-constructed attention and feed-forward modules, applying no dropout and not re-initializing its inputs; `ffn.py` with the `relu_stack`/`gelu` feed-forward variants, `position.py` with a fixed sinusoidal absolute positional encoding added by the task embeddings, `heads.py` with `TokenClassifier`/`RegressionHead`, centralized weight initialization in `initialization.py` — an abstract `WeightInitializer` base with one subclass per scheme (`XavierInitializer`, `ReferenceInitializer`, `DefaultInitializer`, `GPT2Initializer`), applied only by the task models through a single initialization method over the whole model, so sub-level modules do not initialize), per-task configuration dataclasses and `AttentionArchitecture`/`FeedForwardVariant`/`TermGating` enums (`configs.py`) with the multi-term `num_terms`/`term_temperature`/`gate_mode` fields, a `build_model(config)` factory (`factory.py`) that constructs attention/feed-forward from those enums and returns the composed model, and task models as thin glue taking caller-supplied, already-constructed attention and feed-forward modules (`embeddings/<task>.py` + `tasks/<task>.py` — Match3, fuzzy-logic regression, and the native GPT-2-style GrokkedTransformer composition causal decoder in `tasks/composition.py` with paper switches for no LayerNorm/MLP, recurrence, re-embedding, shared memory, and relation mean shift) |
| `compgen/datasets/` | Dataset generators (`generators/`, torch-free, write `.jsonl` — Match3, fuzzy logic, GrokkedTransformer composition, and the coverage-principle ICL compositional tasks `icl_composition.py` with `two_hop`/`parallel_two_hop`/`three_hop`/`non_tree`), the task-agnostic coverage analysis (`coverage.py`: functional k-equivalence, substitution graph, k-coverage, k-cutoff), and PyTorch datasets (`torch_datasets/`, including the on-the-fly fuzzy-logic sampler and composition reader); see `compgen/datasets/README.md` for task specs and usage examples |
| `compgen/losses/` | Reusable objectives: the shared-term supervised contrastive loss and a model-agnostic combined task+contrastive loss |
| `compgen/analytics/` | Reusable, task-agnostic interpretability tools: attention→vector extraction and per-token attention inspection (`attention.py`), PCA projection of representation vectors to (by default) 2D (`projection.py`), scatter/heatmap figure helpers (`plotting.py`), and a model capture helper (`capture.py`) that records per-layer attention and hidden states |
| `compgen/tracking/` | MLflow-backed experiment tracking: run lifecycle and logging of parameters, metrics (with steps), artifacts, and PyTorch models; defaults to the local `sqlite:///mlflow.db` store (artifacts under `mlartifacts/`), overridable via an explicit URI or `MLFLOW_TRACKING_URI` |
| `compgen/training/` | Task-agnostic training/evaluation scaffold: `fit` runs epochs over caller-supplied data and a `step_fn(model, batch) -> (loss, metrics)`, handling optimizer/scheduler, device, seeding, evaluation, best-checkpoint selection, and early stopping; `fit_steps` adds step-based training with periodic evaluation and dense/regular checkpoint cadences; both record runs through `compgen.tracking` |
| `compgen/experiments/` | The retained self-contained PyTorch fuzzy-logic analysis archive with its own README, requirements, and frozen notebook — it imports nothing from the rest of the repo |
| `compgen/runners/` | Runnable experiment entry points that compose the package: the four-model fuzzy-logic contrastive comparison (`fuzzy_logic_contrastive/`, run with `python -m compgen.runners.fuzzy_logic_contrastive`), the GrokkedTransformer composition baseline/attention-contrastive comparison (`grokked_composition/`, run with `python -m compgen.runners.grokked_composition`; see its README), and the coverage-controlled LLM in-context compositional generalization experiment (`llm_icl_coverage/` — OpenAI-compatible chat endpoint with retries/cache/budget and k-cutoff-stratified evaluation, run with `python -m compgen.runners.llm_icl_coverage`; see its README) |
| `notebooks/` | Match3 notebooks comparing Strassen vs. softmax attention |
| `notes/` | Research notes (Obsidian markdown); imported historical idea notes live under `notes/ideas/` and dated session notes under `notes/sessions/` |
| `documents/` | Thesis-authored PDFs (proposal, thesis draft) |
| `papers/` | Literature PDFs plus the organized "Our Papers" tracking sheet (`Thesis.xlsx`); `papers_sheet.csv` mirrors the shared [papers Google Sheet](https://docs.google.com/spreadsheets/d/1TycjNFKNoq5uzxdO63uhjv4kdDDkb9v7qF9FQlV8Hoo/edit?usp=sharing); imported historical paper summaries live under `papers/summaries/` |
| `presentations/` | Slide decks |
| `references/compositional-generalization/` | Frozen historical reference snapshot from the old `compositional-generalization` repo: old code at `references/compositional-generalization/code/`, sample data at `references/compositional-generalization/dataset/demos.json`, original README at `references/compositional-generalization/ORIGINAL_README.md`, and provenance index at `references/compositional-generalization/README.md`; not part of `compgen`, not active code/dependencies, and not runnable from the repo root |
| `openspec/` | OpenSpec planning (active changes + specs) |

## Quickstart

- Library usage and dataset generation: see `compgen/datasets/README.md`.
- Run the contrastive experiment / fuzzy-logic model: see `compgen/experiments/fuzzy_logic_attention_contrastive_pytorch/README.md` (analysis archive); the model, on-the-fly data, and loss now live under `compgen/` (`models/tasks/fuzzy_logic.py`, `datasets/torch_datasets/fuzzy_logic_online.py`, `losses/`).
- Run the four-model fuzzy-logic contrastive comparison (softmax/linear × without/with the response-token attention-code contrastive term): `python -m compgen.runners.fuzzy_logic_contrastive` (see `compgen/runners/fuzzy_logic_contrastive/`).
- Run the GrokkedTransformer composition baseline or attention/contrastive comparison: `python -m compgen.runners.grokked_composition --preset smoke` (see `compgen/runners/grokked_composition/README.md` for the paper-scale preset, dataset reuse, and variant flags).
- Run the coverage-controlled LLM in-context compositional generalization experiment (offline smoke against an in-process mock OpenAI-compatible endpoint): `python -m compgen.runners.llm_icl_coverage --preset smoke --mock-endpoint` (see `compgen/runners/llm_icl_coverage/README.md` for endpoint env vars, presets, and artifacts).
- Match3 model comparisons: open a notebook in `notebooks/` (run with the repo root on `sys.path`).

### Interpretability

`compgen/analytics/` runs on live model outputs. `capture` records per-layer attention, `attention_code` / `attention_row_features` / `attention_matrix_features` turn it into vectors, and `pca_project` projects them to 2D:

```python
import torch
from compgen.analytics import (
    capture, attention_code, attention_row_features, attention_matrix_features,
    token_attention_row, pca_project, plot_projection, plot_attention,
)
from compgen.models import FuzzyLogicConfig, build_model

model = build_model(FuzzyLogicConfig(input_dim=5, hidden_dim=128, num_layers=2, num_heads=8,
                                     qk_head_dim=2, v_head_dim=2, ffn_dim=256))
result = capture(model, torch.rand(32, 16, 5))       # per-layer (B, heads, N, N)
codes = attention_code(result.attentions[-1])         # (B, heads)
row = attention_row_features(result.attentions[-1])   # (B, heads * N)
matrix = attention_matrix_features(result.attentions[-1])  # (B, heads * N * N)
coords = pca_project(codes).coordinates               # (B, 2)
plot_projection(coords)
row = token_attention_row(result.attentions, layer=-1, query_token=-1, average_heads=True)
plot_attention(row)                                   # (N,) attention of the last token
```

`Match3Model.forward(batch, return_attention=True)` returns `(y_hat, hidden_state, attentions)` directly, for callers who prefer the model API over `capture`.

Agent-facing working conventions live in `AGENTS.md`.
