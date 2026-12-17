# Proposal

## Why

After training, there is no qualitative view of what each variant's attention
has learned. The reference "Attention as a Hypernetwork" paper (Schug et al.)
analyzes exactly this on the same fuzzy-logic task family: the response
token's attention scores across heads form a latent code, and embedding those
codes in 2-D reveals clusters aligned with the fuzzy-logic terms. We want the
same qualitative view for our variants.

## What Changes

- After each variant finishes training (best checkpoint reloaded, evaluation
  done), the runner samples a configurable number of held-out examples, runs
  the model with `return_attention`, extracts the final encoder layer's
  response-token attention over key positions across heads (the "row"
  form, `(samples, heads*seq_len)`), and produces a per-variant analysis
  figure pair:
  - a deterministic 2-D PCA scatter (analytics layer, sign-fixed components)
    with two panels colored by each sample's first and second term
    identifiers, plus the explained-variance ratio shown; and
  - a 2-D t-SNE embedding of the same features with a fixed seed — the
    reference paper's embedding method — in three panels colored by target
    label, first term identifier, and second term identifier.
- Both figures are written next to the variant's other artifacts in the run's
  UUID directory (`<run_name>.pca.png`, `<run_name>.tsne.png`) and logged
  through the tracking layer when tracking is on.
- Sampling count is configurable (`pca_samples`); zero disables both figures.
- Feature extraction and both embeddings reuse `compgen.analytics`
  (`attention_row_features`, `PCAProjector`, `plot_projection`) plus
  scikit-learn's t-SNE; nothing is reimplemented.

Assumption recorded: "based on their first and second term types" is
implemented as panels colored by the first and second term identifiers; the
paper's target-label coloring is added as a third view.

## Capabilities

### New Capabilities

- *(none)*

### Modified Capabilities

- `fuzzy-logic-contrastive-experiment`: the per-variant artifacts gain
  post-training PCA and t-SNE visualizations of the final layer's
  response-token attention, with a configurable sample count.

## Impact

- `compgen/runners/fuzzy_logic_contrastive/` — new visualization helper
  (plots or a sibling module), `run.py` call site after evaluation,
  `config.py` (`pca_samples`), `__main__.py` (flag).
- No changes to the losses, model, dataset, or training layers; the analytics
  layer is consumed as-is; t-SNE comes from scikit-learn (already a runtime
  dependency via the analytics layer).
