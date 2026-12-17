# Design

## Context

Positive partners are computed once, in `compgen/losses/contrastive.py`:
`positive_partner_counts(term_ids)` builds an `(N, N, K, K)` broadcast equality
(`same_term[i, j, k, l]`) and collapses with `.any(dim=(2, 3))`, so any shared
term at any position makes a pair positive. `shared_term_contrastive` consumes
that mask; `combined_loss` (losses/combined.py) threads only
`lambda_contrastive` and `temperature`; the fuzzy-logic runner (step.py,
run.py, config.py, `__main__.py`) passes those two plus the representation
form. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- One new, opt-in positive-matching mode ("same position") computed without a
  blow-up in memory or changes to the InfoNCE math.
- A single mode parameter threaded coherently from the CLI to the loss.

**Non-Goals:**
- No new loss formulations (no change to temperature, normalization, or
  averaging).
- No generalization to arbitrary match predicates (e.g., counting shared
  positions, positional permutation invariances) — one new mode only.
- No change to the Match3 notebooks or other tasks.

## Decisions

- **Mode is a simple boolean-style parameter, default "any".** An enum-free
  keyword argument, e.g. `match_position: bool = False` (naming settled at
  implementation; two modes only), on `positive_partner_counts`,
  `shared_term_contrastive`, and `SharedTermContrastiveLoss.__init__`, and a
  pass-through on `combined_loss`. Alternative considered: a string mode
  enum — rejected for now; if a third mode appears, refactor to an enum then.

- **Same-position mask is cheap:** with `term_ids` shaped `(N, K)`, the
  same-position mask is `term_ids[:, None, :] == term_ids[None, :, :]` reduced
  over the K axis (`(N, N, K) -> any over K`), i.e. O(N²K) instead of the
  existing O(N²K²). The existing any-position path keeps its current
  computation. The mask clears the diagonal exactly as today.

- **Runner plumbing mirrors the existing options:** a new `ExperimentConfig`
  field (default = current behavior), a `--positive-match`-style CLI flag on
  `__main__.py`, forwarded by `forward_batch`/`make_step_fn` into
  `combined_loss`, used by `evaluate_split` (which recomputes the contrastive
  diagnostics per split), and logged via `tracking.log_params` alongside
  `temperature` and `contrastive_representation`. Alternative considered:
  reading the mode only at training time — rejected; evaluation and the
  reported positive-partner counts must use the same mode to stay consistent.

- **`avg_positive_partners` stays mode-consistent everywhere:** training-step
  metrics, per-split metrics, and history rows all derive from the same
  mask, so the reported counts automatically reflect the mode.

## Risks / Trade-offs

- [Fewer positives in same-position mode → more anchors excluded from the
  loss and noisier averages] → Acceptable; the loss already anchors-averages
  only over examples with ≥1 positive, and `avg_positive_partners` makes the
  effect visible in diagnostics.
- [A boolean today may need an enum if more modes arrive] → Small, contained
  refactor at that point; documented in the loss docstring.
- [Runner workers pickle the config] → The new field is a plain scalar, so
  the spawn-based parallel path is unaffected.

## Migration Plan

None — purely additive, default behavior unchanged; no artifacts to migrate.

## Open Questions

None.
