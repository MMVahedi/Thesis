# Design

## Context

The runner already reloads `result.best_state_dict` before final evaluation
(run.py), samples batches per split through the seeded on-the-fly generator,
and saves/logs per-variant figures from `plots.py`. The analytics layer
provides `attention_row_features(layer, query_token)` ("row" reduction:
response-token attention over keys across heads), the deterministic
`PCAProjector` / `pca_project` (sign-fixed components), and `plot_projection`
for the scatter. The reference "Attention as a Hypernetwork" paper (Schug et
al., `papers/2406.05816.md`) analyzes the same latent code — the response
token's attention scores across heads — on the same fuzzy-logic task family:
a t-SNE embedding colored by target label and by fuzzy-logic terms shows
clusters corresponding to the terms. This change reproduces that qualitative
view for our variants. See proposal.md for motivation.

## Goals / Non-Goals

**Goals:**
- Per variant: a deterministic PCA scatter (term colorings, explained
  variance) and a paper-style t-SNE scatter (target + term colorings),
  both under a fixed seed.
- Compose existing analytics primitives; no new dimensionality-reduction code
  beyond calling scikit-learn's t-SNE.

**Non-Goals:**
- No linear-probe / decodability classifier (the paper's logistic-regression
  F1 analysis) — deliberately out of scope for now; it can be a follow-up
  change if the visualizations warrant it.
- No interactive or 3-D exploration.
- No changes to training, losses, or the recorded metrics.

## Decisions

- **Feature = "row" form of the final layer's response-token attention**
  (`attention_row_features(attentions[-1], query_token=-1)`), giving one
  vector of `heads * seq_len` attention scores per example — the same latent
  code the paper visualizes (its "code" reduction; one score per head times
  key positions). Alternative: the head-averaged row — rejected as the
  feature; head structure carries the code's dimensions.

- **Both PCA and t-SNE, side by side, per the paper.** PCA is kept for its
  determinism (sign-fixed components) and explained-variance honesty signal;
  t-SNE is the reference's embedding and the better cluster view, so this
  change adopts it rather than deferring it. t-SNE runs with scikit-learn's
  `random_state` fixed to the run seed, making the embedding reproducible
  (the spec's reproducibility scenario). Alternative considered: PCA only —
  rejected after checking the reference, whose cluster finding is the direct
  inspiration for this figure.

- **Colorings:** the PCA figure has two panels (first term id, second term
  id); the t-SNE figure has three panels (target label, first term id,
  second term id), mirroring the paper's Figure 2 (target label on top,
  fuzzy-logic term below). All panels use `plot_projection` onto subplot
  axes with the same shared 2-D coordinates per figure.

- **Sampling: fresh batches from the held-out test split** via the existing
  generator (`sample_batches(..., "test", ...)`) under `torch.no_grad()` with
  the model in eval mode and the best checkpoint loaded — the visualization
  reflects the evaluated model, not the last optimizer state. `pca_samples`
  defaults to 256; 0 disables both figures.

- **Where the code lives:** a helper in the runner (e.g.
  `compgen/runners/fuzzy_logic_contrastive/pca.py`) that takes the model,
  sampled batches, run name, and sample count, and returns both figures;
  `run.py` saves them as `<run_name>.pca.png` and `<run_name>.tsne.png` and
  logs them like the training-curve figure. The helper stays
  experiment-local: the analytics layer supplies the pieces, the runner
  composes them.

## Risks / Trade-offs

- [Two PCA components may explain little variance, making clusters look
  smeared] → Report the explained-variance ratio in the figure; the t-SNE
  panel is the primary cluster view, as in the reference.
- [t-SNE is sensitive to perplexity and sample count, and can suggest
  structure where little exists] → Fix the random state for reproducibility,
  use a moderate perplexity (e.g. 30, scikit-learn's default, revisable),
  keep the sample count modest, and treat the figure as a qualitative
  diagnostic — the probe-based quantitative view is explicitly a follow-up.
- [Attention rows can be dominated by positional mass rather than term
  structure] → The generator produces fixed-length batches without padding;
  interpret the figure as diagnostic, not evidence.
- [Extra forward passes and t-SNE cost per variant] → Bounded by
  `pca_samples` (default 256); t-SNE on 256×(heads·seq_len) is fast.

## Migration Plan

None — additive, gated by a new config field defaulting to on (256) with 0 as
off switch.

## Open Questions

None.
