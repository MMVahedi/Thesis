# llm-icl-compositional-generalization-experiment Specification

## Purpose

Provides a runnable experiment for measuring compositional generalization of
frozen LLMs in context against the coverage boundary: it serialises a
coverage-controlled synthetic task and a prompt demonstration set into few-shot
prompts, queries an OpenAI-compatible chat model, and reports accuracy
stratified by each query's coverage evidence strength.

## Requirements

### Requirement: Few-shot compositional prompt construction

The experiment SHALL construct chat-style few-shot prompts for the controlled
compositional tasks from an explicit task instance, an ordered demonstration
set, and a single query. Each prompt SHALL contain a fixed task instruction
that does not reveal the hidden primitive functions, the demonstration input
and output tokens in the order supplied, and the query input with an answer
prompt. It SHALL support a **direct** format whose demonstration targets
contain only the final output token, and a **chain-of-thought** format whose
demonstration targets include the task's intermediate state token(s) before the
final output, as produced by the dataset layer. Prompt construction SHALL be
deterministic: the same task, demonstration set, ordering, and format SHALL
produce byte-identical prompt text. Answer parsing SHALL extract the final
output token from a model completion; a completion without a parseable answer
SHALL be recorded as unparseable and counted as an incorrect prediction, not
silently dropped.

#### Scenario: Direct prompt contains instruction, demonstrations, and query
- **WHEN** a prompt is built for a task instance, a demonstration list, and a
  query in direct format
- **THEN** the rendered messages contain the instruction, one input–output line
  per demonstration in the supplied order, and the query input followed by the
  answer prompt, and rebuilding with the same inputs gives identical text

#### Scenario: Chain-of-thought prompt exposes intermediate states
- **WHEN** a prompt is built in chain-of-thought format
- **THEN** each demonstration line shows the intermediate state token(s) before
  the final output token, while the query line asks for the answer sequence

#### Scenario: Answer parsing isolates the final output token
- **WHEN** a model completion containing a valid output token, extra prose, or
  no valid token is parsed
- **THEN** the parser returns the final output token when present and marks
  completions with no valid token as unparseable

### Requirement: OpenAI-compatible chat-completions model client

The experiment SHALL call an OpenAI-compatible chat-completions endpoint. The
endpoint base URL, model identifier, request timeout, maximum output tokens,
retry limit, and the name of the environment variable holding the API key SHALL
come from run configuration; the API key SHALL be read from the environment at
request time and SHALL NOT be stored in configuration files, cached responses,
result artifacts, or logs. Requests SHALL be deterministic (temperature 0).
Transient failures (HTTP 429, HTTP 5xx, network timeouts) SHALL be retried with
bounded exponential backoff up to the configured retry limit; persistent
failures SHALL be recorded per evaluation item as request errors and reported
in the run summary. The client SHALL support bounded concurrency, and SHALL
cache responses on disk keyed by a hash of the model and request payload so a
rerun over identical prompts and parameters reuses the cache without issuing
new requests.

#### Scenario: Missing credential fails before any request
- **WHEN** the configured API-key environment variable is unset or empty
- **THEN** the runner fails before issuing any HTTP request with an error naming
  the environment variable, and no credential value appears in any artifact

#### Scenario: Transient errors are retried and bounded
- **WHEN** the endpoint returns a transient error and later succeeds
- **THEN** the request is retried within the configured limit and the
  successful response is used; when retries are exhausted the item is recorded
  as a request error

#### Scenario: Cached rerun issues no new requests
- **WHEN** the same evaluation is run twice with identical model, prompts, and
  request parameters
- **THEN** the second run reuses cached responses and issues no additional HTTP
  requests

#### Scenario: Concurrency stays within the configured limit
- **WHEN** an evaluation with many items is run with a configured concurrency
  bound
- **THEN** the number of in-flight HTTP requests never exceeds that bound

### Requirement: Coverage-stratified in-context evaluation runner

The repository SHALL provide a runnable experiment entry point
(`python -m compgen.runners.llm_icl_coverage`) that composes the dataset layer's
ICL compositional task generator and k-coverage analysis with the prompt builder
and model client. For each configured variant — task structure, demonstration
count, and answer format — the runner SHALL sample a demonstration set from the
task's demonstration pool with the configured seed, compute each evaluation
query's coverage status and k-cutoff relative to exactly the demonstration set
that is rendered in the prompt, query the configured model, and score exact
match of the parsed final output token. Evaluation SHALL cover both the
in-context in-distribution (ID) test split and the out-of-coverage test split.
The run summary SHALL report accuracy stratified by k-cutoff (with 0 denoting
out-of-coverage), by test split, by demonstration count, by task structure, and
by answer format, together with stratum sample counts and unparseable and
request-error counts. A run SHALL write a run directory containing the
resolved configuration, per-item results (including k-cutoff, split, prompt
variant, parsed answer, and correctness), and a summary; artifacts SHALL stay
in gitignored locations, and the run SHALL be logged through the existing
tracking layer when tracking is enabled.

#### Scenario: Tiny run against a local mock endpoint completes end to end
- **WHEN** the runner is invoked on a tiny task configuration with a mock
  OpenAI-compatible endpoint and no external network
- **THEN** it writes config, per-item results, and summary artifacts, and the
  summary contains accuracy by k-cutoff and split with matching sample counts

#### Scenario: k-cutoff is computed against the rendered demonstration set
- **WHEN** an evaluation item is produced for a prompt whose demonstrations are
  the sampled demonstration set
- **THEN** its k-cutoff equals the largest k for which the query lies in the
  k-coverage of that demonstration set (0 when outside 1-coverage), computed
  against exactly the rendered demonstrations, and out-of-coverage test items
  are reported with their computed k-cutoff (expected 0)

#### Scenario: Multiple variants share one sequential run
- **WHEN** the runner is configured with several task structures, demonstration
  counts, or answer formats
- **THEN** it evaluates each variant and writes per-variant results plus an
  aggregate summary distinguishing the variants

### Requirement: Experiment documentation and research framing

The repository documentation SHALL describe the new in-context compositional
generalization experiment: the coverage framework it tests, the model endpoint
configuration (including environment-variable names and a no-cost smoke path
against a local mock), example commands, and the artifact layout; the new
runner and its purpose SHALL appear in the repository layout documentation. A
research note SHALL frame the new branch's questions — coverage boundary and
k-cutoff in context, evidence strength vs. demonstration budget, path ambiguity
under CoT, and demonstration-selection effects — without duplicating
benchmark numbers. Every documented path and command SHALL exist and run from
the repository root.

#### Scenario: Documented paths and commands exist
- **WHEN** repository-relative paths and commands mentioned in the new runner
  documentation and layout docs are checked
- **THEN** each path exists and each documented smoke command is runnable from
  the repository root

#### Scenario: Research note frames the branch
- **WHEN** the research note for the new branch is inspected
- **THEN** it states the coverage-boundary hypotheses for in-context learning
  and links the coverage principle paper and the runner README

### Requirement: Optional coverage evidence reporting
The coverage-stratified in-context evaluation runner SHALL accept an opt-in
coverage-evidence option (`--coverage-evidence` on the CLI and the equivalent
run-configuration setting). When enabled, the runner SHALL write a run-level
`coverage_evidence.json` artifact alongside `config.json`, `items.jsonl`, and
`summary.json`, associating evidence records with each variant, repeat, and
distinct positive k-cutoff observed for that variant/repeat, computed against
the same sampled demonstration set rendered in the prompts. Each evidence record
SHALL carry the subset indices, subsequence pair, matching count, shared
complement contexts, and witness full-sequence pairs. When disabled by default,
the runner SHALL NOT write the artifact and SHALL preserve existing output and
scoring behavior; enabling evidence SHALL NOT issue additional model requests or
change per-item predictions, cutoffs, or summaries.

#### Scenario: Opt-in run writes evidence artifact
- **WHEN** the runner is executed with `--coverage-evidence` against the local
  mock endpoint on a configuration with covered queries
- **THEN** the run directory contains `coverage_evidence.json` with records
  labeled by variant, repeat, and positive k-cutoff, and the run issues no
  additional network requests compared with the same run without the flag

#### Scenario: Default run omits evidence artifact
- **WHEN** the runner is executed without `--coverage-evidence`
- **THEN** no `coverage_evidence.json` file is written, the resolved config
  records the disabled option, and `items.jsonl` and `summary.json` retain their
  existing shapes and contents

#### Scenario: Evidence uses the rendered demonstration set
- **WHEN** two variants use different sampled demonstration sets
- **THEN** their reported coverage evidence is computed against the respective
  demonstration sets used in their prompts, not against another variant's or the
  full demonstration pool

#### Scenario: Out-of-coverage queries add no positive-k evidence entries
- **WHEN** a variant has only k-cutoff 0 for its queries
- **THEN** its evidence section records no positive-k evidence entries
