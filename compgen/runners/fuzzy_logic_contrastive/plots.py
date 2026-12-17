"""Training-curve figures for the fuzzy-logic contrastive experiment.

One figure per model variant: a loss panel and an accuracy panel, each with a
train and a test line over the training epochs. Variants with a non-zero
contrastive coefficient get an additional panel plotting the per-epoch mean
training contrastive loss. Uses the package's plotting convention of returning
figures without writing to disk; the caller (run.py) decides where to save
them.
"""

from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from compgen.training import EpochRecord

# Metric-name suffixes inside a history record's ``eval_metrics`` (named eval
# sets are prefixed, e.g. "test_loss" for the "test" set).
_LOSS_KEY = "loss"
_R2_KEY = "r2"


def _series(history: List[EpochRecord], key: str) -> List[float]:
    return [record.eval_metrics[key] for record in history if record.eval_metrics is not None]


_CONTRASTIVE_KEY = "contrastive_loss"


def _train_series(history: List[EpochRecord], key: str) -> List[float]:
    return [
        record.train_metrics[key]
        for record in history
        if record.train_metrics is not None and key in record.train_metrics
    ]


def plot_training_curves(history: List[EpochRecord], title: str,
                         lambda_contrastive: float = 0.0) -> Figure:
    """Plot per-epoch train/test MSE and R-squared for one variant.

    ``history`` must contain records with eval metrics for both the ``train``
    and ``test`` named eval sets (see ``compgen.training.fit``). MSE is the
    primary regression metric; R² fills the second panel. For a variant whose
    contrastive coefficient is not zero, a third panel plots the per-epoch mean
    training contrastive loss from the history's training metrics; for a
    zero-coefficient variant the figure stays at two panels. Accuracy stays in
    the recorded history and metrics rather than on the chart.
    """
    epochs = [record.epoch for record in history if record.eval_metrics is not None]
    if not epochs:
        raise ValueError("history contains no per-epoch evaluation metrics to plot")

    contrastive = lambda_contrastive != 0.0
    ncols = 3 if contrastive else 2
    figure, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    figure.suptitle(title)
    mse_ax, r2_ax = axes[0], axes[-1]

    for name, color in (("train", "tab:blue"), ("test", "tab:orange")):
        mse_ax.plot(epochs, _series(history, f"{name}_{_LOSS_KEY}"), color=color, label=name)
        r2_ax.plot(epochs, _series(history, f"{name}_{_R2_KEY}"), color=color, label=name)

    mse_ax.set(title="Loss (task MSE)", xlabel="Epoch", ylabel="MSE")
    r2_ax.set(title="R\u00b2 (per-example, reference form)", xlabel="Epoch", ylabel="R\u00b2")

    if contrastive:
        contrastive_ax = axes[1]
        contrastive_ax.plot(
            epochs, _train_series(history, _CONTRASTIVE_KEY),
            color="tab:green", label="train",
        )
        contrastive_ax.set(title="Loss (contrastive term)", xlabel="Epoch", ylabel="Contrastive loss")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    figure.tight_layout()
    return figure


def history_to_dict(history: List[EpochRecord]) -> List[Dict[str, object]]:
    """Serialize a fit history so callers can dump it as JSON."""
    rows: List[Dict[str, object]] = []
    for record in history:
        row: Dict[str, object] = {
            "epoch": record.epoch,
            "train_loss": record.train_loss,
            **record.train_metrics,
            "improved": record.improved,
        }
        if record.eval_metrics is not None:
            row.update(record.eval_metrics)
        rows.append(row)
    return rows
