# LLM in-context compositional generalization (coverage-controlled)

This runner evaluates **compositional generalization in in-context learning of
LLMs**, anchored on the coverage-principle framework (Chang et al.,
arXiv:2505.20278; ICLR 2026, *Characterizing Pattern Matching and Its Limits
on Compositional Task Structures*; originally titled *The Coverage Principle:
A Framework for Understanding Compositional Generalization*).

When a frozen LLM receives demonstrations of a controlled compositional task
in its prompt, does it recombine learned constituents — and when does it fall
back to pattern matching? The prompt's demonstration set is the model's only
evidence about the hidden random primitives, so the runner treats the
**rendered demonstration set `D_ctx`** as the observed set and computes each
evaluation query's **k-cutoff** (the largest `k` for which the query lies in
the k-coverage of `D_ctx`; `0` when outside 1-coverage) using the task-agnostic
coverage analysis in `compgen/datasets/coverage.py`. It then queries an
OpenAI-compatible chat endpoint and reports exact-match accuracy stratified
by k-cutoff, test split, demonstration count, task structure, and answer
format. An opt-in `--coverage-evidence` flag additionally records the
subsequence equivalence witnesses behind positive query cutoffs.

## Task structures

The four controlled structures from the paper (generator:
`compgen/datasets/generators/icl_composition.py`):

| Structure | Wiring | Inputs |
| --- | --- | --- |
| `two_hop` | `b = f1(x1, x2)`, `t = f2(b, x3)` | 3 |
| `parallel_two_hop` | `b1 = f1(x1, x2)`, `b2 = f2(x3, x4)`, `t = f3(b1, b2)` | 4 |
| `three_hop` | `b1 = f1(x1, x2)`, `b2 = f2(b1, x3)`, `t = f3(b2, x4)` | 4 |
| `non_tree` | `b = f1(x1, x2)`, `t = f2(b, x2, x3)` (`x2` has two paths) | 3 |

Each task instance has three splits: a **demonstration pool** (seen-domain
primitive applications), an **in-context ID test set** (unseen combinations of
seen-domain primitive applications), and **out-of-coverage test** (at least
one unseen primitive application). Prompts show demonstrations as lines
`A B C -> D`; the `cot` answer format shows intermediate primitive outputs in
parentheses before the final answer (`A B C -> (G) D`). The hidden primitive
tables never appear in a prompt.

## Offline smoke run (no network, no API key)

```bash
python -m compgen.runners.llm_icl_coverage --preset smoke --mock-endpoint
```

This starts an in-process mock OpenAI-compatible endpoint on localhost
(`127.0.0.1`), runs the full HTTP/cache/scoring path over the `smoke` preset
(2 structures × 2 demonstration counts × 2 answer formats = 8 variants,
16 queries each), and writes a UUID-named run directory under
`results/llm_icl_coverage_smoke/<run_id>/` containing:

- `config.json` — resolved configuration,
- `items.jsonl` — one row per evaluated query (query inputs, expected output,
  intermediates, `k_cutoff`, `covered`, `covered_at_k_max`, `split`,
  `answer_format`, `parsed_answer`, `correct`, `unparseable`, `request_error`,
  `cached`, `attempts`, `usage`, `response`),
- `summary.json` — accuracy and counts overall, stratified by `k_cutoff`,
  `split`, `demonstration_count`, `structure`, `answer_format`,
  `split|k_cutoff`, and per variant.

Rerunning the same command reuses the response cache
(`data/llm_icl_coverage_cache/`, gitignored) and makes **zero** new requests
(the mock endpoint reports `requests=0`).

To also write witness evidence for the distinct positive k-cutoffs in each
variant/repeat:

```bash
python -m compgen.runners.llm_icl_coverage --preset smoke --mock-endpoint \
  --coverage-evidence --output-dir /tmp/opencode/llm_icl_coverage_smoke_evidence
```

This adds `coverage_evidence.json` to each run directory; the flag is off by
default, and enabling it does not issue extra model requests or change item and
summary scoring.

## Real endpoint run

Set the API key in the environment variable named by `--api-key-env`
(default `OPENAI_API_KEY`) and point `--base-url` / `--model` at any
OpenAI-compatible chat-completions endpoint:

```bash
export OPENAI_API_KEY="sk-..."
python -m compgen.runners.llm_icl_coverage \
  --preset small \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o-mini \
  --structures two_hop non_tree \
  --demo-counts 8 24 \
  --answer-formats direct cot \
  --max-requests 2000
```

The API key is read from the environment at client construction, sent only in
the `Authorization` header, and never written to config, cache, result files,
or logs. A missing key fails before any request with an error naming the
environment variable (the mock-active smoke path is the only exception).

## Endpoint contract

`POST {base_url}/chat/completions` with JSON body
`{"model": ..., "messages": [...], "temperature": 0, "max_tokens": ..., "n": 1}`.
The response must contain `choices[0].message.content`; `usage` is recorded
when present. Transient failures (HTTP 429, HTTP 5xx, network errors/timeouts)
are retried with bounded exponential backoff (`--max-retries`,
`--backoff-base`, `--max-backoff`); other 4xx responses fail the item
immediately. Per-item request errors and unparseable completions are counted
in the summary and scored as incorrect.

## Configuration and flags

Presets:

| Preset | token set | demo pool | ID/OOD test | k_max | variants | max_requests | tracking | output dir |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 5 | 24 | 8 / 8 | 5 | 8 (two_hop, non_tree × {4, 12} × {direct, cot}) | 500 | off | `results/llm_icl_coverage_smoke` |
| `small` | 10 | 256 | 32 / 32 | 8 | 8 (two_hop, non_tree × {8, 24} × {direct, cot}) | 2000 | on | `results/llm_icl_coverage` |
| (default) | 8 | 128 | 32 / 32 | 8 | 1 (`two_hop`, 8 demos, direct) | 500 | on | `results/llm_icl_coverage` |

Flags override the preset:

- Task / coverage: `--token-set-size`, `--seen-ratio`, `--demo-pool-size`,
  `--id-test-size`, `--ood-test-size`, `--token-alphabet`, `--dataset-seed`,
  `--k-max`.
- Variants: `--structures` (any of `two_hop`, `parallel_two_hop`,
  `three_hop`, `non_tree`; space- or comma-separated), `--demo-counts`,
  `--answer-formats` (`direct`, `cot`). Supplying any of these builds the
  Cartesian product over the supplied (or preset) lists.
- Sampling / request budget: `--repeats`, `--seed` (demonstration sampling),
  `--max-requests` (network-attempt budget; cache hits do not count).
- Client: `--base-url`, `--model`, `--api-key-env`, `--max-tokens`,
  `--timeout`, `--max-retries`, `--backoff-base`, `--max-backoff`,
  `--max-concurrency`, `--cache-dir`.
- Runtime: `--output-dir`, `--tracking-uri`, `--no-track`,
  `--coverage-evidence`, `--mock-endpoint`, `--mock-delay`.

## Caching, concurrency, and budget behavior

- Responses are cached on disk by SHA-256 of the canonical request payload
  (`model` + `messages` + `temperature: 0` + `max_tokens`), so identical
  prompts and parameters are served from the cache on reruns.
- Concurrent requests are bounded by `--max-concurrency` (default 4).
- `--max-requests` caps network request attempts (cache misses and retries);
  the run aborts with a budget error before exceeding the cap.
- `--mock-delay` adds a per-response delay to the mock endpoint for local
  concurrency checks.

## Coverage definitions

`compgen/datasets/coverage.py` implements functional k-equivalence (Def. 3.1),
the substitution graph (Def. 3.2), k-coverage, and per-query k-cutoff over
arbitrary fixed-length token sequences; see `compgen/datasets/README.md` for
the API and examples. For a query evaluated by this runner, `k_cutoff` is the
largest `k ∈ [1, k_max]` at which the query lies in the k-coverage of the
prompt's own sampled demonstration set `D_ctx`; `covered_at_k_max` flags a
cutoff saturated at `k_max`. Out-of-coverage test items normally receive
`k_cutoff = 0`, but computed values are reported rather than assumed.

## Optional coverage evidence artifact

With `--coverage-evidence` (or `ExperimentConfig(coverage_evidence=True)`), the
runner writes `coverage_evidence.json` alongside the run's other artifacts.
The resolved `config.json` records the boolean option, and the artifact has
this shape:

```json
{
  "run_id": "<run-id>",
  "records": [
    {
      "variant": "two_hop_n12_direct",
      "repeat": 0,
      "k": 1,
      "subset_indices": [0, 1],
      "subsequence_a": ["A", "D"],
      "subsequence_b": ["C", "E"],
      "matching_count": 1,
      "shared_complements": [["B"]],
      "witness_pairs": [[["A", "D", "B"], ["C", "E", "B"]]]
    }
  ]
}
```

Each record comes from `compute_coverage_evidence` for the variant/repeat's own
sampled demonstration set and a distinct positive `k_cutoff` observed for that
variant/repeat. Records carry fields from `CoverageEvidence` plus `variant`,
`repeat`, and `k`. If a variant has no positive cutoffs, it contributes no
records. The file is always written when the flag is on (with `records: []` if
empty) and is never written when the flag is off; no additional model requests
are made.

## Notes and current non-goals

- Results/artifacts are gitignored (`results/*`, `data/`, `*.jsonl`).
- The runner uses only the standard library for HTTP/JSON; it adds no runtime
  dependency to `requirements.txt` and does not import torch.
- Hidden-state/mechanistic analysis (e.g. representation clustering) and
  local open-weight model backends are out of scope for this API-only runner.
