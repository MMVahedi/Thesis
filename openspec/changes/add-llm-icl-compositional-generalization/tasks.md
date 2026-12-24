# Tasks

## 1. ICL compositional task generator (dataset layer)

- [ ] 1.1 Add `compgen/datasets/generators/icl_composition.py` with a typed
  `ICLTaskStructure` enum (`TWO_HOP`, `PARALLEL_TWO_HOP`, `THREE_HOP`,
  `NON_TREE`), an `ICLTaskConfig` dataclass (structure, token-set size, seen
  ratio default 0.7, demo-pool size, ID/OOD test sizes, token alphabet, seed),
  and one declarative wiring table for the four structures (2-HOP
  `t=f2(f1(x1,x2),x3)`; PARALLEL-2-HOP `b1=f1(x1,x2)`, `b2=f2(x3,x4)`,
  `t=f3(b1,b2)`; 3-HOP `b1=f1(x1,x2)`, `b2=f2(b1,x3)`, `t=f3(b2,x4)`; NON-TREE
  `b=f1(x1,x2)`, `t=f2(b,x2,x3)`), with random primitive tables and a seeded
  seen-domain split; verify the module imports with torch unavailable in the
  interpreter, and two runs with the same config/seed produce identical task
  instances.
- [ ] 1.2 Implement split generation: demonstration pool of tuples whose every
  primitive application uses seen-domain inputs, in-context ID test set
  (seen-domain tuples absent from the pool), and out-of-coverage test set (at
  least one primitive application on an unseen-domain input); each record
  carries input tokens, final output token, intermediate token(s) in
  composition order, coverage-type/split metadata, and the generator writes
  JSON Lines plus a task-instance JSON following the offline-dataset
  convention. Verify every demo uses only seen primitive applications, every
  ID test item is absent from the pool, every out-of-coverage item uses an
  unseen primitive application, every record's output token equals the composed
  primitive value, and records round-trip through JSON Lines.
- [ ] 1.3 Document the ICL generator configuration, token alphabet default, and
  usage example in `compgen/datasets/README.md`; verify the documented tiny
  generation command runs from the repository root and produces the expected
  files.

## 2. Task-agnostic k-coverage analysis (dataset layer)

- [ ] 2.1 Add `compgen/datasets/coverage.py` implementing the paper's
  definitions over observed example sequences and outputs: behavior maps per
  nonempty proper index subset, functional k-equivalence (at least k distinct
  co-occurrences with consistent outputs), substitution-graph edges, and
  k-coverage via lazy reachability from observed inputs. Verify with
  hand-computed tiny cases: a query inside coverage, a query outside coverage,
  a known k threshold where coverage appears/disappears, and a pair with
  conflicting outputs across shared contexts creating no edge.
- [ ] 2.2 Add per-query k-cutoff computation: the largest k in `[1, K_max]`
  for which the query lies in k-coverage (0 when outside 1-coverage) plus a
  `covered_at_k_max` flag; verify cover sets are monotone
  (`Cover_{k+1} ⊆ Cover_k`), k-cutoff equals the largest covered k on a
  hand-computed 2-HOP example, and the analysis works for different sequence
  lengths and a non-numeric token alphabet without structure-specific code.
- [ ] 2.3 Document the coverage API, the Def. 3.1/3.2 terms, and a usage
  example in `compgen/datasets/README.md`; verify the documented example runs
  from the repository root and prints coverage/cutoff for a tiny observed set.

## 3. Prompt builder and answer parser

- [ ] 3.1 Add `compgen/runners/llm_icl_coverage/prompts.py` building the
  chat-request messages: fixed instruction that does not reveal the hidden
  primitive functions, demonstration lines in supplied order, and the query
  line ending at the answer prompt, in a direct format (final output only) and
  a chain-of-thought format (intermediate token(s) before the final output).
  Verify rebuilding with the same task, demonstration set, ordering, and format
  gives byte-identical messages, and that CoT prompts include the intermediate
  tokens carried by the records.
- [ ] 3.2 Implement final-answer parsing from model completions (strip CoT
  parentheses/extra prose, extract the alphabet output token, mark missing
  tokens as `unparseable` and score them incorrect) and add `compgen/runners/
  llm_icl_coverage/__init__.py` exports; verify parser cases for a bare token,
  a token in explanatory text, a CoT answer sequence, an empty completion, and
  a prompt-echoing completion.

## 4. OpenAI-compatible chat-completions client

- [ ] 4.1 Add `compgen/runners/llm_icl_coverage/client.py` using only the
  standard library: POST `{base_url}/chat/completions` with JSON body (`model`,
  `messages`, `temperature: 0`, `max_tokens`, `n: 1`), bearer auth header from
  the configured environment variable, response-content extraction, and usage
  capture. Verify against a local in-process mock HTTP server (no external
  network) that a request returns the mock content and usage fields.
- [ ] 4.2 Implement bounded exponential-backoff retries for transient failures
  (HTTP 429, HTTP 5xx, network timeout/`URLError`) and immediate non-retry
  errors for other 4xx responses, surfacing the failure per item. Verify with
  the mock server failing transiently N times then succeeding (request count
  equals N+1) and with a persistent failure recorded as a request error after
  the retry limit.
- [ ] 4.3 Add the on-disk response cache keyed by a hash of model + messages +
  temperature + max_tokens, bounded concurrency, and a `max_requests` budget
  counting cache-missing network calls only. Verify a second identical run
  issues zero mock-server requests, observed in-flight requests never exceed
  the configured bound, and exceeding the budget aborts before extra requests
  are sent.
- [ ] 4.4 Handle credentials safely: missing environment variable fails fast
  with an error naming the variable before any request; the key value is put
  only in the authorization header. Verify a missing-key run issues zero mock
  requests and that a sentinel key value never appears in config dumps, cache
  files, item rows, logs, or summaries.

## 5. Coverage-stratified runner, CLI, and reporting

- [ ] 5.1 Add `compgen/runners/llm_icl_coverage/config.py` with typed enums and
  dataclasses (`ICLAnswerFormat`, model-client config, variant and run
  config, run presets) and validation rejecting invalid settings (e.g.,
  demonstration count above pool size, seen ratio outside `(0, 1)`); verify a
  resolved config serialises to JSON and invalid variants are rejected before
  any run.
- [ ] 5.2 Add `compgen/runners/llm_icl_coverage/run.py` implementing the
  variant/repeat loop: generate or reuse task data, sample each prompt's
  demonstration set `D_ctx` with a seeded RNG, compute k-cutoffs of the
  variant's ID/out-of-coverage test queries against exactly `D_ctx` via the
  coverage module, build prompts, query through the client, parse and score
  exact-match accuracy, and write `config.json`, `items.jsonl` (with k-cutoff,
  split, answer format, parsed answer, correctness, error flags) and
  `summary.json` (accuracy and counts by k-cutoff, split, demonstration count,
  structure, and answer format, plus unparseable and error counts) under the
  gitignored `results/llm_icl_coverage/` directory, with optional logging via
  `compgen.tracking`. Verify with a tiny mock-endpoint run that every split and
  stratum has consistent counts and that reported k-cutoffs match the coverage
  computation on the rendered demonstration set.
- [ ] 5.3 Add `compgen/runners/llm_icl_coverage/__main__.py` CLI flags,
  `smoke`/`small` presets, and an in-process `--mock-endpoint` option serving
  an OpenAI-compatible `/v1/chat/completions` endpoint on localhost so the full
  HTTP path runs offline. Verify the documented smoke command runs from the
  repository root with no network and no API key, writes the run artifacts,
  and a rerun reuses the cache with the mock request counter unchanged.
- [ ] 5.4 Add `compgen/runners/llm_icl_coverage/README.md` documenting the
  branch's experiment, environment variables, model endpoint configuration,
  presets, examples, cache/budget behavior, and artifact layout; verify every
  documented command and path exists and the smoke command runs as written.

## 6. Research note, layout docs, and final integration check

- [ ] 6.1 Add `notes/in_context_compositional_generalization_llms.md` with the
  notes frontmatter (`title`, `aliases`, `tags`, `status`, `created`) framing
  the new branch: the coverage-boundary hypothesis for ICL, research questions
  (k-cutoff vs. accuracy, evidence strength vs. demonstration budget, path
  ambiguity under CoT, demonstration-selection effects), the mapping of the
  paper's framework to prompt demonstrations, and links to the paper and runner
  README. Verify the note parses as markdown with the required frontmatter
  keys and referenced paths exist.
- [ ] 6.2 Update `AGENTS.md` and the root `README.md` (layout and runners
  lists) to describe the new dataset generator/coverage modules and the
  `llm_icl_coverage` runner/branch; verify every documented path exists and no
  stale path references were introduced.
- [ ] 6.3 Run the end-to-end integration check: torch-free import check of
  the generator/coverage modules, a multi-variant smoke run (at least two
  structures × two demonstration counts × both answer formats) against the
  mock endpoint, a deterministic rerun using the cache, and inspection of
  config/items/summary artifacts and tracking output; verify all pass and the
  run summary distinguishes the variants by k-cutoff and split.
