# Proposal

## Why

The shared-term contrastive loss currently counts two examples as positive
partners whenever their term-identifier sets share at least one term, regardless
of *where* in the term sequence the shared term sits (order-insensitive, any
column pairing). For the fuzzy-logic task — where term order within a sample is
meaningful — comparing a shared term at the same position is a stricter,
order-sensitive notion of "same" that may shape the learned representation
differently. There is no way to select this variant today.

## What Changes

- Add a configurable positive-matching mode to the shared-term contrastive
  loss: the existing "any position" mode (default, unchanged) and a new "same
  position" mode in which two examples are positives only when they share at
  least one term identifier at the *same column index* of the term sequence.
- Expose the mode through the combined loss and through the fuzzy-logic
  contrastive experiment (config field + CLI flag), threaded to the loss.
- All existing defaults and behaviors stay exactly as they are; the option is
  opt-in.

Assumption recorded: "shared sample in the same order" is interpreted as
"shared term at the same position (column index) in the term-identifier
sequence"; term columns themselves are compared by identifier equality.

## Capabilities

### New Capabilities

- *(none)*

### Modified Capabilities

- `losses-layer`: the shared-term contrastive loss and positive-partner
  accounting gain an optional same-position positive-matching mode; default
  behavior is unchanged.
- `fuzzy-logic-contrastive-experiment`: the experiment's configurable settings
  gain the positive-matching mode (config + CLI), passed through to the loss.

## Impact

- `compgen/losses/contrastive.py` — `positive_partner_counts`,
  `shared_term_contrastive`, `SharedTermContrastiveLoss` gain a mode parameter.
- `compgen/losses/combined.py` — `combined_loss` threads the mode through.
- `compgen/runners/fuzzy_logic_contrastive/` — `config.py` (new field),
  `__main__.py` (CLI flag), `step.py` (`make_step_fn` / `forward_batch`), and
  `run.py` (evaluation + tracked params) pass the mode through.
- No model, dataset, or training-engine changes.
