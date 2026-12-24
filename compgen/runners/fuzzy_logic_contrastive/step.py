"""Training step for the fuzzy-logic contrastive experiment.

The step computes the regression task loss on the response (last) token and,
when the contrastive coefficient is positive, adds the shared-term contrastive
term over the final-layer response-token attention code across heads. It reuses
the package's model, loss, and combined-loss primitives rather than defining any
of them here.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from compgen.analytics import stack_layers
from compgen.losses import combined_loss


@dataclass
class BatchOutput:
    """Everything one forward pass produces for a batch."""

    total_loss: torch.Tensor
    task_loss: torch.Tensor
    contrastive_loss: torch.Tensor
    average_positives: torch.Tensor
    prediction: torch.Tensor  # response-token prediction, shape (batch, 1)
    target: torch.Tensor  # regression target, shape (batch, 1)


def forward_batch(
    model: torch.nn.Module,
    batch,
    lambda_contrastive: float = 0.0,
    temperature: float = 1.0,
    representation: str = "code",
    match_position: bool = False,
) -> BatchOutput:
    """Run one batch and compute the task (+ optional contrastive) loss.

    With a positive ``lambda_contrastive`` the model is asked for attention and
    the final-layer representation selected by ``representation`` (see
    ``compgen.analytics.stack_layers``) is passed to the package's combined
    loss; with a zero coefficient the contrastive term is skipped entirely,
    matching the reference baseline behavior. ``match_position`` selects the
    positive-partner mode (``True`` = shared term at the same column index;
    ``False``, the default, = shared term at any position).
    """
    if lambda_contrastive > 0:
        prediction, attentions = model(batch.x, return_attention=True)
        codes: Optional[torch.Tensor] = stack_layers(
            attentions[-1], reducer=representation
        )
    else:
        prediction = model(batch.x)
        codes = None

    response = prediction[:, -1]
    task_loss = F.mse_loss(response, batch.y)
    total, task, contrastive, positives = combined_loss(
        task_loss,
        batch.term_ids,
        representations=codes,
        lambda_contrastive=lambda_contrastive,
        temperature=temperature,
        match_position=match_position,
    )
    return BatchOutput(
        total_loss=total,
        task_loss=task,
        contrastive_loss=contrastive,
        average_positives=positives,
        prediction=response,
        target=batch.y,
    )


def make_step_fn(
    lambda_contrastive: float = 0.0,
    temperature: float = 1.0,
    representation: str = "code",
    match_position: bool = False,
) -> Callable[[torch.nn.Module, object], Tuple[torch.Tensor, dict]]:
    """Build a ``step_fn(model, batch) -> (loss, metrics)`` for ``compgen.training.fit``."""

    def step_fn(model: torch.nn.Module, batch) -> Tuple[torch.Tensor, dict]:
        output = forward_batch(
            model, batch, lambda_contrastive, temperature, representation,
            match_position,
        )
        metrics = {
            "contrastive_loss": float(output.contrastive_loss.detach()),
            "avg_positive_partners": float(output.average_positives.detach()),
        }
        return output.total_loss, metrics

    return step_fn


def make_eval_step_fn() -> Callable[[torch.nn.Module, object], Tuple[torch.Tensor, dict]]:
    """Build a task-only evaluation step: MSE/RMSE, stable R², within-0.05 accuracy.

    The contrastive term is deliberately excluded so that evaluation loss and
    task metrics stay comparable across baseline and contrastive variants and
    against ``evaluate_split``'s ``mse`` / ``rmse`` / ``r2`` /
    ``within_005_accuracy``. R² is computed over the whole evaluation batch
    against the target variance rather than per example, whose near-zero
    variance can make the reference per-example ratio blow up.
    """

    def eval_step(model: torch.nn.Module, batch) -> Tuple[torch.Tensor, dict]:
        prediction = model(batch.x)[:, -1]
        task_loss = F.mse_loss(prediction, batch.y)
        error = (prediction - batch.y).squeeze(-1)
        target = batch.y.squeeze(-1)
        sse = error.square().sum()
        sst = (target - target.mean()).square().sum().clamp_min(1e-12)
        metrics = {
            "accuracy": float((error.abs() <= 0.05).sum() / error.numel()),
            "mse": float(task_loss.detach()),
            "rmse": float(task_loss.detach().sqrt()),
            "r2": float((1.0 - sse / sst).detach()),
        }
        return task_loss, metrics

    return eval_step