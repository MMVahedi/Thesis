---
title: In-Context Compositional Generalization in LLMs (Coverage Principle)
aliases:
  - LLM ICL compositional generalization
  - Coverage boundary in in-context learning
  - Coverage-controlled ICL benchmark
tags:
  - transformers
  - compositional-generalization
  - in-context-learning
  - llms
  - coverage-principle
  - research
status: idea
created: 2026-12-24
---

# In-Context Compositional Generalization in LLMs (Coverage Principle)

Related: [[attention_contrastive_compositional_generalization]]

## Motivation

The thesis has so far studied compositional generalization by training small
Transformers from scratch. This branch asks the same question for **in-context
learning (ICL) of LLMs**: when a frozen model receives demonstrations of a
compositional task in its prompt, when does it recombine learned constituents
— and when does it fall back to pattern matching?

The anchor paper is Chang et al., *The Coverage Principle: A Framework for
Understanding Compositional Generalization* ([arXiv:2505.20278](https://arxiv.org/abs/2505.20278),
ICLR 2026; retitled from v2 as *Characterizing Pattern Matching and Its Limits
on Compositional Task Structures*). It defines a **data-centric boundary** for
pattern-matching generalization:

- **Functional k-equivalence (Def. 3.1)**: subsequences `a, a'` at index set
  `I` are functionally k-equivalent in an observed set `D` iff they share at
  least `k` distinct complement-context co-occurrences and agree on the
  output in every shared context.
- **Substitution graph (Def. 3.2)** and **k-coverage**: inputs connected to
  an observed input through substitutions of functionally k-equivalent
  subsequences.
- **k-cutoff**: for a query, the largest `k` for which it lies in k-coverage
  of `D` (0 when outside 1-coverage).

The paper shows for GPT-2 models trained from scratch that k-cutoff predicts
accuracy, that minimal coverage (`k = 1`) is weak evidence, that required
data grows as `n^c` with token-set size `n` (`c ≈ 2–2.5`), that **path
ambiguity** (a variable influencing the output through multiple paths) blocks
even in-domain generalization, and that CoT reduces data needs but does not
resolve path ambiguity.

## Mapping the framework to ICL

In-context learning is a natural test bed for the coverage principle: the
hidden primitive functions are random, so a pretrained LLM cannot know them
from pretraining — the **demonstration set rendered in the prompt (`D_ctx`)** is
the only task evidence, i.e. the "observed set".

- Generate the paper's four controlled structures (random primitive tables
  over a token set): `two_hop`, `parallel_two_hop`, `three_hop`, and
  `non_tree` (path ambiguity: `x2` reaches the output through two paths).
- Each task instance provides a demonstration pool, an in-context ID test set
  (seen-domain primitive applications in unseen combinations), and an
  out-of-coverage test set (at least one unseen primitive application).
- For every prompt, compute each evaluation query's k-cutoff **relative to
  exactly the sampled demonstration set `D_ctx`** via the task-agnostic
  coverage analysis; then measure exact-match accuracy stratified by k-cutoff,
  split, demonstration count, structure, and answer format (`direct` vs.
  `cot`).

## Research questions

- **RQ1 — Coverage boundary in context.** Does the coverage boundary predict
  ICL accuracy? Specifically: is accuracy at `k = 0` (outside 1-coverage of the
  prompt's demonstrations) near chance, and does accuracy rise with k-cutoff?
- **RQ2 — Evidence strength and demonstration budget.** How does accuracy
  depend on the number of witnessing contexts `k` and on the number of
  demonstrations? Does the paper's sample-complexity scaling with token-set
  size re-emerge in context as a demonstration-budget scaling law? Is `k = 1`
  sufficient in-context, or does ICL also need stronger evidence?
- **RQ3 — Path ambiguity and CoT.** Does the `non_tree` structure degrade ICL
  even inside canonical ID coverage? Does chain-of-thought demonstration
  format (intermediate tokens in parentheses) help, and does it leave path
  ambiguity unresolved as in the paper?
- **RQ4 — Demonstration selection.** Does selecting demonstrations to
  maximize k-coverage improve ICL accuracy beyond uniform sampling?
- **Future (out of scope for the API-only harness):** open-weight models with
  hidden-state access could test whether the representation-clustering
  signature (IICG-style cosine gaps on intermediate states) also emerges
  during in-context learning, and whether our attention-code/contrastive
  interventions transfer to an LLM setting.

## Experiment plan

- **Structures:** `two_hop`, `parallel_two_hop`, `three_hop`, `non_tree`.
- **Independent variables:** task structure, number of in-context
  demonstrations, answer format (`direct` / `cot`), token-set size, seed
  (repeats).
- **Splits / strata:** in-context ID test vs. out-of-coverage test; accuracy
  by k-cutoff (`k = 0, 1, ..., k_max`, with `covered_at_k_max` saturation
  flag) and by `split|k_cutoff`.
- **Metrics:** exact-match accuracy and counts per stratum, unparseable and
  request-error rates, token usage, cached/network request counts.
- **Controls:** random hidden primitives make pretraining knowledge useless;
  out-of-coverage accuracy gives a chance-level reference (`1 / |X|`);
  k-cutoff is computed from the rendered demonstrations, not assumed.

## Implementation

- Runner: [`compgen/runners/llm_icl_coverage/`](../compgen/runners/llm_icl_coverage/README.md)
  (`python -m compgen.runners.llm_icl_coverage --preset smoke --mock-endpoint`
  runs offline; see its README for endpoint/env-var configuration and
  artifacts).
- Dataset layer: `compgen/datasets/generators/icl_composition.py` (four task
  structures + splits) and `compgen/datasets/coverage.py` (task-agnostic
  k-coverage / k-cutoff); documented in `compgen/datasets/README.md`.
- Planning artifacts: change `add-llm-icl-compositional-generalization`
  under `openspec/changes/` (proposal, delta specs, design, tasks).
- Literature bookkeeping: the paper is registered in `papers/Thesis.xlsx`
  ("Our Papers") and `papers/papers_sheet.csv` (arXiv PDFs v1 and v3 under
  `papers/`).

## Cautions

- API providers are not guaranteed deterministic at temperature 0; the
  runner caches responses and records the exact response text per item.
- Computed k-cutoff of an out-of-coverage split item is reported rather than
  assumed to be 0 (substitution chains can occasionally cover them).
- Tokenization can bias symbol ICL; the default alphabet is single-character
  (`A..Z`, `a..z`, `0..9`).
- Costs grow with demonstration count × test items × variants; use
  `--max-requests`, caching, and the small presets.
