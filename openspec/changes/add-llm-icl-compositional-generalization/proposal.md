# Proposal

## Why

The thesis has so far studied compositional generalization by training small
Transformers from scratch on synthetic tasks. A new research branch extends the
question to **in-context learning (ICL) of large language models**: when a frozen
LLM receives demonstrations of a compositional task in its prompt, when does it
recombine learned constituents — and when does it fall back to pattern matching?

"The Coverage Principle: A Framework for Understanding Compositional
Generalization" (Chang et al., arXiv:2505.20278; retitled from v2 as
*Characterizing Pattern Matching and Its Limits on Compositional Task
Structures*, ICLR 2026) supplies a data-centric framework for this question:
generalization through pattern matching is bounded by the **k-coverage** of the
observed data — the set of inputs reachable by substitutions of functionally
k-equivalent subsequences — and a query's **k-cutoff** (the strength of evidence
witnessing its equivalences) predicts whether it generalizes. The paper verifies
these predictions for GPT-2 models trained from scratch, not for in-context
learning with frozen LLMs, where the prompt's demonstrations are the "dataset".
This change adds the first planned experiment of the new branch: a
coverage-controlled synthetic ICL benchmark that tests the coverage boundary
in context.

## What Changes

- Add a torch-free generator for the paper's four controlled compositional task
  structures — 2-HOP, PARALLEL-2-HOP, 3-HOP, and NON-TREE (path ambiguity) —
  parameterised by token-set size, seen-domain fraction, sample sizes, and seed.
  It produces the hidden primitive functions, a demonstration pool, an
  in-context in-distribution (ID) test set, and an out-of-coverage test set.
- Add a task-agnostic coverage analysis utility implementing functional
  k-equivalence, the substitution graph, and k-coverage (paper Def. 3.1/3.2),
  and computing each evaluation query's k-cutoff (evidence strength) relative to
  an arbitrary in-context demonstration set.
- Add a few-shot prompt builder for the synthetic tasks (direct and
  chain-of-thought demonstration formats) that serialises demonstrations plus a
  query into a single chat prompt.
- Add an OpenAI-compatible chat-completions client configured from environment
  variables and run configuration (base URL, API-key env var, model), with
  retry/backoff, bounded concurrency, and on-disk response caching.
- Add a runnable experiment runner under `compgen/runners/` that samples prompt
  contexts at configurable demonstration counts, strata each query by its
  k-cutoff, queries the configured LLM(s), and reports accuracy stratified by
  k-cutoff / coverage boundary, demonstration count, task structure, and CoT
  mode, with run config/summary artifacts and tracking through the existing
  tracking layer.
- Add a research note framing the new branch and update the repository layout
  documentation.

Non-goals: hidden-state/mechanistic analysis (IICG-style clustering) and
attention interventions, which need open-weight model access and belong to a
follow-up local-model change; fine-tuning; natural-language compositionality
benchmarks.

## Capabilities

### New Capabilities

- `llm-icl-compositional-generalization-experiment`: runnable coverage-controlled
  in-context compositional generalization experiment — prompt builder,
  OpenAI-compatible chat-completions client, k-cutoff-stratified evaluation
  runner, and reporting.

### Modified Capabilities

- `dataset-layer`: adds the ICL compositional task generator (controlled task
  structures, hidden primitive functions, in-context ID and out-of-coverage
  splits) and the task-agnostic k-coverage / k-cutoff computation.

## Impact

- New files: ICL compositional generator under
  `compgen/datasets/generators/icl_composition.py`, coverage analysis under
  `compgen/datasets/coverage.py`, runner package
  `compgen/runners/llm_icl_coverage/` (config, prompts, client, run,
  `__main__`), a research note under `notes/`, and documentation updates.
- No new runtime dependencies: HTTP and JSON through the Python standard
  library; no PyTorch model or training-layer changes.
- Runtime requires network access to an OpenAI-compatible endpoint and a
  credential supplied via an environment variable; generated datasets, response
  caches, and results stay in gitignored locations (`data/`, `results/`,
  `*.jsonl`).
