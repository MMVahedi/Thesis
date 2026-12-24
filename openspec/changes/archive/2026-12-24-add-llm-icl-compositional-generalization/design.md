# Design

## Context

See `proposal.md` for motivation and the delta specs for behavioral
requirements. The new branch studies compositional generalization in
in-context learning (ICL) of LLMs, anchored on "The Coverage Principle"
(Chang et al., arXiv:2505.20278; retitled v2+ as *Characterizing Pattern
Matching and Its Limits on Compositional Task Structures*, ICLR 2026).

The paper's framework (to be reimplemented natively in this repo, not
vendored):

- **Functional k-equivalence (Def. 3.1)**: subsequences `a, a'` at index set
  `I ⊂ [ℓ]` are functionally k-equivalent in observed set `D` iff they share
  at least `k` distinct complement-context co-occurrences `b` in `D` and agree
  on the output for every shared context.
- **Substitution graph** `G^(D,k)`: vertices are all inputs `X^ℓ`; an edge
  joins any two inputs that differ only by a pair of functionally k-equivalent
  subsequences at some `I`. **k-coverage (Def. 3.2)** is the set of inputs
  connected to at least one observed input in `D`.
- **k-cutoff**: for an evaluation query, the largest `k` at which it lies in
  the k-coverage of `D` (0 when outside 1-coverage).
- **Coverage algorithm (Alg. 1)**: build behavior maps
  `Behav[I][a][b] = f(x)` for all nonempty proper `I`; for each pair `a, a'`
  compute shared contexts `CoOcc` and require `|CoOcc| ≥ k` with consistent
  outputs; add edges; take connected components containing `D`.

The paper's four controlled structures (confirmed against the author
repository `kaistAI/coverage-principle`):

| Structure | Primitives | Wiring (inputs → output) |
| --- | --- | --- |
| 2-HOP | `f1, f2 : X² → X` | `b = f1(x1, x2)`, `t = f2(b, x3)`; 3 inputs |
| PARALLEL-2-HOP | `f1, f2, f3 : X² → X` | `b1 = f1(x1, x2)`, `b2 = f2(x3, x4)`, `t = f3(b1, b2)`; 4 inputs |
| 3-HOP | `f1, f2, f3 : X² → X` | `b1 = f1(x1, x2)`, `b2 = f2(b1, x3)`, `t = f3(b2, x4)`; 4 inputs |
| NON-TREE | `f1 : X² → X`, `f2 : X³ → X` | `b = f1(x1, x2)`, `t = f2(b, x2, x3)`; `x2` reaches `t` through two paths (path ambiguity) |

Key paper findings the experiment is designed to probe in an ICL setting:
instance accuracy is predicted by the number of contexts witnessing a
functional equivalence (k-cutoff); even minimal coverage (k=1) is weak
evidence; path ambiguity blocks ID generalization even with near-exhaustive
data and persists under CoT; representation clusters on intermediate states
(IICG) align with evidence strength; and from-scratch the required data grows
as `n^c` with `n` = token set size and `c ∈ [2, 2.5)`.

Repository constraints shaping the design:

- One package `compgen/`; dataset generators are torch-free and write JSON
  Lines; runnable experiments live under `compgen/runners/` and compose the
  package; run artifacts are gitignored (`data/`, `results/`, `*.jsonl`).
- Runtime is pinned in `requirements.txt` (Python 3.12, torch, mlflow, ...).
  We add **no** runtime dependencies: the OpenAI-compatible client uses the
  standard library (`urllib.request`, `json`, `hashlib`, `concurrent.futures`).
- `ALL code uses PyTorch` applies to deep-learning frameworks; the LLM backend
  is an external HTTP API, so no framework is introduced and no torch import
  is needed in the generator, coverage analysis, or client.
- Environment: RTX 2060 (sm_75), remote/headless — the experiment must have a
  no-network smoke path.

## Goals / Non-Goals

**Goals:**

- Reproduce the paper's task semantics and k-coverage algorithm as reusable,
  torch-free, deterministic modules in the dataset layer.
- Provide a coverage-controlled ICL evaluation harness for OpenAI-compatible
  chat models: few-shot prompt construction (direct and CoT), k-cutoff
  stratification relative to the rendered prompt's demonstration set, bounded
  cost/concurrency, response caching, and stratum-level reporting.
- Keep the branch extensible to future local open-weight model analysis
  without changing the dataset/coverage contracts.

**Non-Goals:**

- Hidden-state/mechanistic analysis (IICG-style cosine clustering, causal
  tracing, attention interventions) — API models expose no activations; this
  belongs to a follow-up local-model change.
- Local HuggingFace model backends and fine-tuning.
- Reproducing the paper's from-scratch GPT-2 training runs or its exact JSON
  data format (we reuse the semantics, not the artifact layout).
- Natural-language compositionality benchmarks; only the controlled synthetic
  structures.
- Demo-selection policy optimization (coverage-maximizing selection) as a
  shipped algorithm; the design only leaves the demonstration selection point
  configurable.

## Decisions

### 1. What counts as the "observed set" in ICL

In the paper `D` is the fixed training set. In ICL the only task evidence the
model receives is the demonstration set rendered in the prompt, so coverage and
k-cutoff are computed relative to the **rendered demonstration set `D_ctx`** of
each prompt. The generator additionally marks a static "seen domain" per
primitive function (fraction `0.7` of its domain, as in the paper's code) to
define the canonical splits from which queries are drawn:

- **demonstration pool**: tuples whose every primitive application uses seen
  domain inputs; `D_ctx` is sampled from this pool at the configured
  demonstration count;
- **in-context ID test set**: tuples on seen-domain primitive applications
  whose full combination is absent from the demonstration pool;
- **out-of-coverage test set**: tuples with at least one primitive application
  on an unseen-domain input (therefore never present in any demo).

The runner attaches the actual `k_cutoff` (computed w.r.t. `D_ctx`) to every
evaluated query, so ID-test items naturally spread over k = 1..K and k = 0,
while out-of-coverage items are expected to be k = 0. Results report accuracy
by both canonical split and empirical k-cutoff; an unexpected non-zero cutoff
on an out-of-coverage item is reported rather than hidden.

### 2. Task generator structure and tokens

A single torch-free module `compgen/datasets/generators/icl_composition.py`
defines a typed `ICLTaskStructure` enum (`TWO_HOP`, `PARALLEL_TWO_HOP`,
`THREE_HOP`, `NON_TREE`) and a config dataclass (structure, token-set size,
seen ratio, demo-pool size, test sizes, seed, token alphabet). Each structure
is described declaratively by its primitive arities and wiring so all four
share one sampling/seen-domain/test-generation routine instead of four copied
scripts. Advanced generator details such as the `same_f12` trick from the
reference repo are not ported.

Token strings default to uppercase latin letters (`A..Z`) for |X| ≤ 26, then
lowercase/digits if a larger set is requested, because single characters are
typically single tokens in modern tokenizers while the paper's `<t_0>` markers
are not. The prompt serialization never includes the hidden primitive functions
(only demonstrations); the generated task instance JSON with the mappings is
kept for debugging/coverage computation.

Generator outputs: a JSON-serialisable task instance plus three splits
(`demonstrations`, `id_test`, `ood_test`) written as JSON Lines per the
dataset-layer convention, each record carrying input tokens, output token,
intermediate token(s) in composition order (for CoT), and structure metadata.
Generation is deterministic for a seed.

### 3. Coverage algorithm implementation

`compgen/datasets/coverage.py` is task-agnostic: inputs are observed sequences
with their output tokens plus a sequence length and alphabet, no knowledge of
which task structure produced them.

- Stage 1: for each nonempty proper index subset `I` of `[ℓ]` (for ℓ ≤ 4 this
  is at most 14 subsets), build `Behav[I][x_I][x_{I^c}] = output`.
- Stage 2: for each `I`, for each unordered pair of distinct observed
  I-subsequences `a, a'`, compute `CoOcc = keys(a) ∩ keys(a')`; if
  `|CoOcc| ≥ k` and outputs agree on all of `CoOcc`, record the pairwise
  functional k-equivalence and the applicable substitution edges between any
  two inputs sharing a complement `b ∈ CoOcc` with I-subsequences `a, a'`.
- Stage 3 / coverage: rather than materialising `X^ℓ` vertices, lazily BFS the
  substitution graph from the observed inputs (generating neighbours via the
  recorded equivalence classes and all complement contexts), so k-coverage is
  the reachable set. For each query, membership in the BFS reachable set gives
  coverage at `k`; the k-cutoff is the largest `k ∈ [1, K_max]` with the query
  covered (0 if not covered at k=1), with a `covered_at_k_max` flag to record
  saturation at the cap.
- `K_max` is configurable (default 8, matching the paper's sweep range).
  Runtime is bounded by O(2^ℓ · |D|²) for the pair scans plus the lazy BFS;
  demo sets are small (tens to low hundreds).

Alternative considered: porting the reference `determine_coverage.py`
directly; rejected because it is coupled to the paper's dataset JSON format
and we want a task-agnostic, reusable contract.

### 4. Prompt format and answer parsing

`compgen/runners/llm_icl_coverage/prompts.py` renders chat messages: a fixed
system instruction (learn the hidden rule from examples; answer with the
output symbol only) and a user message listing demonstrations in supplied
order, one per line in a fixed delimiter format, followed by the query line
ending at the answer prompt. Default format sketch (final delimiter fixed in
implementation, documented in the runner README):

```text
A B C -> D
E F G -> H
...
A B C ->
```

Chain-of-thought demonstrations list the intermediate token(s) in parentheses
before the final token in composition order (`... -> (B1 B2) D` for multi-hop
structures that produced intermediates), matching the dataset records. The
answer parser scans the completion for the final token in the alphabet and
returns it; completions with no alphabet token (after stripping the answer
prompt echo if any) are `unparseable` and scored incorrect. Parsing strips the
optional CoT parentheses so both formats yield the final token.

### 5. OpenAI-compatible client

`compgen/runners/llm_icl_coverage/client.py` is a small standard-library HTTP
client:

- `POST {base_url}/chat/completions` with a JSON body (`model`, `messages`,
  `temperature: 0`, `max_tokens`, `n: 1`), `Authorization: Bearer <key>`,
  `Content-Type: application/json`.
- Config: `base_url`, `model`, `api_key_env` (default `OPENAI_API_KEY`, read at
  call time via `os.environ`), request timeout (default 60 s), max retries
  (default 5), base backoff (default 1 s, exponential with jitter, cap ~30 s),
  max in-flight requests (default 4), and cache directory (default under the
  gitignored `data/llm_icl_coverage_cache/`).
- Retry transient failures only: HTTP 429, HTTP 5xx, `URLError`, timeouts.
  Other 4xx responses fail the item immediately (recorded as request error with
  status and truncated message — never the key).
- Cache key: SHA-256 of canonical JSON `{model, messages, temperature,
  max_tokens}`; cache value: the response message content plus token usage when
  supplied. Cache lookups happen before any network call, so reruns with
  identical prompts issue no HTTP requests.
- Concurrency via `concurrent.futures.ThreadPoolExecutor` bounded by config;
  a budget cap (`max_requests` counted only for actual network calls, i.e.
  cache misses) aborts the run before exceeding it.
- Secrets: the API key is read from the environment and placed only into the
  request header; it is never written to config dumps, cache files, result
  artifacts, or error messages.

Alternatives considered: `openai` SDK — rejected to avoid adding a pinned
dependency for a thin HTTP call; `requests` — not pinned in requirements, so
use stdlib.

### 6. Runner orchestration, variants, and artifacts

`compgen/runners/llm_icl_coverage/` mirrors the existing runners:

- `config.py`: typed enums/dataclasses (`ICLAnswerFormat.DIRECT`/`COT`,
  model client config, variant list). Variants vary task structure,
  demonstration count, and answer format; shared settings live at the run
  level. Reject invalid combinations (e.g. demo count > pool size, unseen
  ratio outside (0, 1)) before running.
- `run.py`: for each variant and repeat seed: generate/reuse the task data,
  sample the demonstration set `D_ctx` of the configured size from the pool,
  compute k-cutoffs of the variant's evaluation queries w.r.t. `D_ctx`, build
  prompts, query the model (using cache), parse answers, score exact match,
  write item rows. Then aggregate the summary across variants/repeats and splits
  by k-cutoff, split, demo count, structure, and answer format (with stratum
  counts, unparseable and error counts). Artifacts go under
  `results/llm_icl_coverage/<run_uuid>/` (`config.json`, `items.jsonl`,
  `summary.json`) and the run logs parameters/metrics/artifacts through
  `compgen.tracking` when tracking is enabled.
- `__main__.py`: argparse CLI flags for the main knobs plus two presets
  (`smoke`, `small`). A built-in `--mock-endpoint` option starts an in-process
  `http.server` on `127.0.0.1` serving `/v1/chat/completions` with deterministic
  answers, so the documented smoke command exercises the real HTTP, retry, and
  cache paths without network or credentials.

Sampling defaults keep costs bounded: tiny default test sizes per split
(e.g. 16–32 per variant), `max_requests` guard, one response per prompt.
`temperature 0` is requested, but providers may still be nondeterministic; the
cache makes a fixed run reproducible and results record the exact response
text.

### 7. Placement and documentation

- `compgen/datasets/generators/icl_composition.py`,
  `compgen/datasets/coverage.py` (dataset layer additions, torch-free, also
  documented in `compgen/datasets/README.md`).
- `compgen/runners/llm_icl_coverage/` with its own `README.md` (environment
  variables, presets, budget notes, artifact layout).
- Root `README.md` and `AGENTS.md`: add the new branch/runner to the layout and
  runners list; update the papers-sheet mention if needed.
- New research note `notes/in_context_compositional_generalization_llms.md`
  framing the branch (RQs, coverage adaptation, experiment matrix, links to
  this change and the runner README).
- No manifest change: `requirements.txt` stays as pinned; the new code uses
  only stdlib + existing package helpers.

## Risks / Trade-offs

- **[Non-deterministic LLM APIs despite `temperature 0`]** → cache responses;
  report exact response text and per-item outputs; do not silently average over
  duplicates.
- **[Tokenization of task symbols biases ICL]** → default to single-character
  alphabets (uppercase letters) and document that the alphabet is part of the
  task configuration; record token usage from API responses when present.
- **[Prompt length / cost grows with demonstration count]** → sample small
  test sizes and cap `max_requests`; cache; keep demonstration counts modest by
  default; report total tokens used.
- **[Coverage computation cost at larger `|X|` and ℓ=4]** → lazy BFS instead
  of enumerating `X^ℓ`; restrict default `|X|` for 4-input structures; expose
  `K_max` and demo sizes as config.
- **[Spec/implementation drift on k-cutoff of generated out-of-coverage
  items]** → results record computed k-cutoff and `covered_at_k_max`; tests
  assert agreement between the coverage computation and reported cutoffs rather
  than hard-coding "OOD ⇒ 0".
- **[Outbound network/credentials in an unattended run]** → fail fast if the
  API-key env var is missing; mock endpoint for smoke; no secrets in artifacts.
- **[Scope creep into mechanistic analysis]** → API-only; hidden-state work is
  explicitly a separate future change with local open-weight models.

## Migration Plan

Additive change: new modules, new runner, docs and a research note. No existing
models, losses, datasets, or runners change behavior. Rollback is deleting the
new files/runner and restoring the two docs. (No schema or persisted-state
migration.)

## Open Questions

- Which OpenAI-compatible model list to evaluate first (and budget) — a run
  configuration decision, not a schema/design dependency.
- Whether demonstration selection should also be exposed as a pluggable policy
  interface now or added when the first coverage-maximizing selection experiment
  is planned — can be deferred without affecting the current contracts.
