"""Post-training PCA and t-SNE views of the response-token attention code.

After a variant trains, the runner samples held-out examples and embeds the
final encoder layer's response-token attention over key positions across
heads — the "row" form of the latent code the reference "Attention as a
Hypernetwork" paper visualizes (Schug et al.: t-SNE of these codes clusters by
fuzzy-logic term). Two figures are produced from the same features:

- a deterministic PCA scatter (`compgen.analytics.PCAProjector`, sign-fixed
  components) with two panels colored by the first and second term ids and
  the explained-variance ratio in the suptitle; and
- a t-SNE scatter (scikit-learn, `random_state` fixed from the run seed) with
  three panels colored by target label, first term id, and second term id.

Figures are returned, not saved (the package's plotting convention); run.py
writes them into the invocation's result directory.
"""

from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from sklearn.manifold import TSNE

from compgen.analytics import attention_row_features, plot_projection
from compgen.analytics.projection import pca_project


def _collect_features(model, batches, max_samples: int):
    """Run the model over sampled batches and stack latent-code features.

    Returns (features, first_term_ids, second_term_ids, target_labels) with
    exactly ``min(total available, max_samples)`` rows; features are the final
    layer's response-token attention rows flattened over heads and keys
    (``(n, heads * seq_len)``), detached to numpy float64.
    """
    model.eval()
    features, first, second, targets = [], [], [], []
    collected = 0
    with torch.no_grad():
        for batch in batches:
            if collected >= max_samples:
                break
            _, attentions = model(batch.x, return_attention=True)
            features.append(
                attention_row_features(attentions[-1], query_token=-1).detach()
            )
            term_ids = batch.term_ids.detach()
            first.append(term_ids[:, 0])
            second.append(term_ids[:, 1])
            targets.append(batch.y.detach().squeeze(-1))
            collected += term_ids.shape[0]

    if collected == 0:
        raise ValueError("no sampled batches to build attention features from")
    features = torch.cat(features)[:max_samples].cpu().numpy().astype(np.float64)
    return (
        features,
        torch.cat(first)[:max_samples].cpu().numpy(),
        torch.cat(second)[:max_samples].cpu().numpy(),
        torch.cat(targets)[:max_samples].cpu().numpy(),
    )


def _panel_figure(
    coordinates: np.ndarray,
    panel_specs: List[Tuple[str, np.ndarray, str]],
    suptitle: str,
    cmap_note: str,
) -> Figure:
    """One row of ``plot_projection`` panels sharing the same coordinates."""
    figure, axes = plt.subplots(1, len(panel_specs), figsize=(5 * len(panel_specs), 4))
    axes = np.atleast_1d(axes)
    for ax, (title, labels, cmap) in zip(axes, panel_specs):
        plot_projection(coordinates, labels=labels, cmap=cmap, ax=ax, title=title)
    figure.suptitle(suptitle + f" ({cmap_note})")
    figure.tight_layout()
    return figure


def plot_attention_pca(
    model,
    batches,
    max_samples: int,
    run_name: str,
    seed: int = 0,
) -> Optional[Tuple[Figure, Figure]]:
    """PCA and t-SNE figures of the response-token attention latent code.

    ``model`` must expose ``forward(x, return_attention=True)``. ``batches``
    are sampled held-out batches; at most ``max_samples`` examples are used.
    Returns ``(pca_figure, tsne_figure)``, or ``None`` when ``max_samples``
    is zero (visualization disabled).
    """
    if max_samples <= 0:
        return None

    features, first, second, targets = _collect_features(model, batches, max_samples)
    n = len(features)
    if n < 2:
        raise ValueError("at least two samples are required for PCA/t-SNE")

    projection = pca_project(features, n_components=2)
    ev = projection.explained_variance_ratio
    pca_figure = _panel_figure(
        projection.coordinates,
        [
            ("First term id", first, "viridis"),
            ("Second term id", second, "viridis"),
        ],
        f"{run_name}: PCA of response-token attention code",
        f"explained variance {ev[0]:.2f}, {ev[1]:.2f}",
    )

    embedding = TSNE(n_components=2, random_state=seed).fit_transform(features)
    tsne_figure = _panel_figure(
        embedding,
        [
            ("Target label", targets, "viridis"),
            ("First term id", first, "viridis"),
            ("Second term id", second, "viridis"),
        ],
        f"{run_name}: t-SNE of response-token attention code",
        f"perplexity {TSNE(n_components=2).perplexity:g}",
    )
    return pca_figure, tsne_figure
