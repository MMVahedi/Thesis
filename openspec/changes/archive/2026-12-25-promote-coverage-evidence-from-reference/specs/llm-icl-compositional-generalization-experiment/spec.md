# Spec Delta

## ADDED Requirements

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
