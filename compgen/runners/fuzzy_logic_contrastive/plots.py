"""Training-curve figures for the fuzzy-logic contrastive experiment.

One figure per model variant: a loss panel and an R² panel, each with a train
and a test line over the recorded evaluation steps. Variants with a non-zero
contrastive coefficient get an additional panel plotting the recorded training
contrastive loss. Uses the package's plotting convention of returning figures
without writing to disk; the caller (run.py) decides where to save them.
"""

from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from compgen.training import EpochRecord, StepRecord

# Metric-name suffixes inside a history record's ``eval_metrics`` (named eval
# sets are prefixed, e.g. "test_loss" for the "test" set).
_LOSS_KEY = "loss"
_R2_KEY = "r2"


def _series(history, key: str) -> List[float]:
    return [record.eval_metrics[key] for record in history if record.eval_metrics is not None]


_CONTRASTIVE_KEY = "contrastive_loss"


def _train_series(history, key: str) -> List[float]:
    return [
        record.train_metrics[key]
        for record in history
        if record.train_metrics is not None and key in record.train_metrics
    ]


def _is_step_history(history) -> bool:
    return bool(history) and hasattr(history[0], "step")


def _x_label(history) -> str:
    return "Step" if _is_step_history(history) else "Epoch"


def plot_training_curves(
    history,
    title: str,
    lambda_contrastive: float = 0.0,
) -> Figure:
    """Plot train/test task MSE and R² for one variant.

    ``history`` may be either step-based (``StepRecord`` from ``fit_steps``) or
    epoch-based (``EpochRecord`` from ``fit``) and must contain records with
    eval metrics for both the ``train`` and ``test`` named eval sets. MSE is
    the primary regression metric; R² fills the second panel. For a variant
    whose contrastive coefficient is not zero, a third panel plots the mean
    training contrastive loss from the history's training metrics; for a
    zero-coefficient variant the figure stays at two panels. Accuracy stays in
    the recorded history and metrics rather than on the chart.
    """
    x_values = [
        record.step if hasattr(record, "step") else record.epoch
        for record in history
        if record.eval_metrics is not None
    ]
    if not x_values:
        raise ValueError("history contains no evaluation metrics to plot")

    contrastive = lambda_contrastive != 0.0
    ncols = 3 if contrastive else 2
    figure, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    figure.suptitle(title)
    mse_ax, r2_ax = axes[0], axes[-1]
    x_label = _x_label(history)

    for name, color in (("train", "tab:blue"), ("test", "tab:orange")):
        mse_ax.plot(
            x_values, _series(history, f"{name}_{_LOSS_KEY}"), color=color, label=name
        )
        r2_ax.plot(x_values, _series(history, f"{name}_{_R2_KEY}"), color=color, label=name)

    mse_ax.set(title="Loss (task MSE)", xlabel=x_label, ylabel="MSE")
    r2_ax.set(title="R\u00b2 (split)", xlabel=x_label, ylabel="R\u00b2")

    if contrastive:
        # Contrastive training metrics are recorded on training-history rows,
        # which may be denser than evaluation rows; align on their own x values.
        contrastive_records = [
            record for record in history
            if record.train_metrics is not None and _CONTRASTIVE_KEY in record.train_metrics
        ]
        contrastive_x = [
            record.step if hasattr(record, "step") else record.epoch
            for record in contrastive_records
        ]
        contrastive_ax = axes[1]
        contrastive_ax.plot(
            contrastive_x,
            [record.train_metrics[_CONTRASTIVE_KEY] for record in contrastive_records],
            color="tab:green",
            label="train",
        )
        contrastive_ax.set(
            title="Loss (contrastive term)", xlabel=x_label, ylabel="Contrastive loss"
        )

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    figure.tight_layout()
    return figure


def history_to_dict(history) -> List[Dict[str, object]]:
    """Serialize a fit history so callers can dump it as JSON."""
    rows: List[Dict[str, object]] = []
    for record in history:
        index_key = "step" if hasattr(record, "step") else "epoch"
        index_value = record.step if hasattr(record, "step") else record.epoch
        row: Dict[str, object] = {
            index_key: index_value,
            "train_loss": record.train_loss,
            **record.train_metrics,
            "improved": getattr(record, "improved", False),
        }
        if record.eval_metrics is not None:
            row.update(record.eval_metrics)
        rows.append(row)
    return rows
