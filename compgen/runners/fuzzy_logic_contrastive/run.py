"""Orchestration for the fuzzy-logic four-model contrastive experiment.

Builds the on-the-fly dataset and each model variant, trains through
``compgen.training.fit_steps`` with reference-scale step-based training, evaluates
the reference splits, writes a per-variant metrics JSON, and records each run
through ``compgen.tracking``. After evaluation each variant also gets
post-training PCA and t-SNE figures of the final layer's response-token
attention code (see ``pca.py``; aligned with the reference "Attention as a
Hypernetwork" latent-code analysis), gated by ``pca_samples``.

Training batches are streamed on the fly from the generator instead of being
pre-sampled, so the reference budget (50,000 steps at batch size 128) runs in
constant memory. The learning-rate schedule is the reference per-step linear
warmup followed by cosine decay, and weight decay applies selectively to 2-D
weights only.
"""

import json
import logging
import math
import os
import random
import uuid
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
import matplotlib.pyplot as plt
import torch

# Keep MLflow's agent hints and INFO chatter out of the run output before the
# tracking module (which imports mlflow) is loaded.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
logging.getLogger("mlflow").setLevel(logging.WARNING)

from compgen import tracking
from compgen.datasets.torch_datasets.fuzzy_logic_online import FuzzyLogicOnlineGenerator
from compgen.models.attentions import (
    LinearAttention,
    MultiTermAttention,
    SoftmaxAttention,
)
from compgen.models.configs import TermGating
from compgen.models.ffn import GeluFFN
from compgen.models.tasks.fuzzy_logic import FuzzyLogicModel
from compgen.runners.fuzzy_logic_contrastive.config import ExperimentConfig, Variant
from compgen.runners.fuzzy_logic_contrastive.pca import plot_attention_pca
from compgen.runners.fuzzy_logic_contrastive.plots import plot_training_curves
from compgen.runners.fuzzy_logic_contrastive.step import (
    forward_batch,
    make_eval_step_fn,
    make_step_fn,
)
from compgen.training import fit_steps

_SPLITS = ("train", "test", "id", "ood")

# Experiment-local label -> concrete attention class. The model layer has no
# registry; this runnable experiment constructs attention objects here. Only the
# architectures this study compares are listed.
_ATTENTION_BY_LABEL = {
    "softmax": SoftmaxAttention,
    "linear": LinearAttention,
    "multiterm": MultiTermAttention,
}

_TERM_GATING_BY_LABEL = {
    "fixed": TermGating.FIXED,
    "global": TermGating.GLOBAL,
    "head": TermGating.HEAD,
}


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA GPU")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_generator(config: ExperimentConfig) -> FuzzyLogicOnlineGenerator:
    return FuzzyLogicOnlineGenerator(
        config.num_variables,
        config.num_terms,
        frac_test=config.frac_test,
        frac_ood_conj=config.frac_ood_conj,
        seed=config.seed,
    )


def sample_batches(generator, config, split, count, device, batch_offset: int = 0):
    return [
        generator.sample(
            config.batch_size, config.seq_len, split, batch_offset + index, device
        )
        for index in range(count)
    ]


def train_batch_stream(generator, config, device, max_steps):
    """Yield fresh training batches on the fly for step-based training.

    Each step samples a new batch from the generator using a fixed per-step
    seed, avoiding materializing the full training budget in memory.
    """
    for step in range(max_steps):
        yield generator.sample(
            config.batch_size, config.seq_len, "train", step, device
        )


def build_model(config: ExperimentConfig, attention_type: str, device) -> FuzzyLogicModel:
    # Experiment-local composition: construct the attention and feed-forward
    # modules here (this study varies the attention architecture and wants the
    # model placed on the run device) and hand them to the task model.
    attention_cls = _ATTENTION_BY_LABEL[attention_type]
    extra_kwargs = {}
    if attention_type == "multiterm":
        extra_kwargs = dict(
            num_terms=config.multiterm_num_terms,
            term_temperature=config.multiterm_term_temperature,
            gate_mode=_TERM_GATING_BY_LABEL[config.multiterm_gate_mode],
        )
    attention = attention_cls(
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        qk_head_dim=config.qk_head_dim,
        v_head_dim=config.v_head_dim,
        dtype=torch.float64,
        device=str(device),
        **extra_kwargs,
    )
    ffn = GeluFFN(
        hidden_dim=config.hidden_dim,
        ffn_dim=config.ffn_dim,
        dropout_rate=config.dropout_rate,
        dtype=torch.float64,
        device=str(device),
    )
    return FuzzyLogicModel(
        input_dim=config.input_dim,
        attention=attention,
        ffn=ffn,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        dropout_rate=config.dropout_rate,
        use_norm=config.use_norm,
        dtype=torch.float64,
        device=str(device),
    )


def build_optimizer(model: torch.nn.Module, config: ExperimentConfig):
    # Reference selective weight decay: decay only >=2-D weight matrices and
    # exempt 1-D parameters (biases and LayerNorm gains/biases). AdamW keeps
    # the decay decoupled from the gradient update.
    decay, no_decay = [], []
    for parameter in model.parameters():
        (no_decay if parameter.ndim == 1 else decay).append(parameter)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": config.weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def learning_rate_at(step, total_steps, peak_lr, warmup_steps, min_lr):
    """Reference per-step LR: linear warmup then cosine decay to ``min_lr``.

    Mirrors the reference schedule (Optax counts warmup inside decay_steps):
    linear warmup from 0 to ``peak_lr`` over the first ``warmup_steps``, then
    cosine decay toward ``min_lr``.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    reference_decay_steps = total_steps - warmup_steps
    progress = (step - warmup_steps) / max(1, reference_decay_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer, config: ExperimentConfig, total_steps: int):
    """Reference per-step warmup + cosine schedule; ``None`` when disabled."""
    if not config.use_scheduler:
        return None
    peak_lr = config.learning_rate
    if peak_lr <= 0:
        raise ValueError("learning_rate must be positive")
    if not 0 <= config.min_learning_rate <= peak_lr:
        raise ValueError("min_learning_rate must be in [0, learning_rate]")

    def factor(step: int) -> float:
        return (
            learning_rate_at(
                step,
                total_steps,
                peak_lr,
                config.warmup_steps,
                config.min_learning_rate,
            )
            / peak_lr
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def evaluate_split(model, generator, config, split, device, lambda_contrastive) -> dict:
    """Regression + contrastive metrics for one split.

    Primary metrics are MSE/RMSE and within-0.05 accuracy; R² is computed over
    the full split (1 - SSE/SST) rather than per example, avoiding blow-ups on
    sequences whose targets have near-zero variance.
    """
    model.eval()
    match_position = config.positive_match == "same_position"
    steps = config.num_eval // config.batch_size
    totals = {
        "mse": 0.0,
        "mae": 0.0,
        "sum_y": 0.0,
        "sum_y2": 0.0,
        "within_005_accuracy": 0.0,
        "contrastive_loss": 0.0,
        "avg_positive_partners": 0.0,
    }
    seen = 0
    with torch.no_grad():
        for index in range(steps):
            batch = generator.sample(config.batch_size, config.seq_len, split, index, device)
            output = forward_batch(
                model,
                batch,
                lambda_contrastive,
                config.temperature,
                config.contrastive_representation,
                match_position,
            )
            error = (output.prediction - output.target).squeeze(-1)
            target = batch.y.squeeze(-1)
            seen += error.numel()
            totals["mse"] += float(error.square().sum())
            totals["mae"] += float(error.abs().sum())
            totals["sum_y"] += float(target.sum())
            totals["sum_y2"] += float(target.square().sum())
            totals["within_005_accuracy"] += float((error.abs() <= 0.05).sum())
            totals["contrastive_loss"] += float(output.contrastive_loss)
            totals["avg_positive_partners"] += float(output.average_positives)

    mse = totals["mse"] / seen
    sst = totals["sum_y2"] - (totals["sum_y"] ** 2) / seen
    metrics = {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": totals["mae"] / seen,
        "r2": 1.0 - totals["mse"] / max(sst, 1e-12),
        "within_005_accuracy": totals["within_005_accuracy"] / seen,
        "contrastive_loss": totals["contrastive_loss"] / steps,
        "avg_positive_partners": totals["avg_positive_partners"] / steps,
    }
    return metrics


def _loggable(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


def _write_history(history, path: Path) -> None:
    """Write the step-based training history as one JSON object per line.

    Each line carries the optimizer step, that step's training loss, the step
    metrics, and (when present) evaluation metrics from that step. Older
    epoch-based records with an ``epoch`` attribute are still supported.
    """
    with path.open("w") as stream:
        for record in history:
            row = {"train_loss": record.train_loss}
            if hasattr(record, "step"):
                row["step"] = record.step
            else:
                row["epoch"] = record.epoch
            row.update(record.train_metrics)
            if record.eval_metrics is not None:
                row.update({key: value for key, value in record.eval_metrics.items()})
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def run_variant(
    config: ExperimentConfig, variant: Variant, device, output_dir: Path,
    run_id: str = "", parallel: bool = False,
) -> dict:
    """Train and evaluate one variant; write and return its metrics."""
    # One torch thread per variant, on every path: concurrent workers must not
    # oversubscribe the CPU cores, and identical thread settings keep float
    # reduction order (hence metrics) bit-identical between the sequential and
    # concurrent paths. Throughput comes from running variants concurrently.
    torch.set_num_threads(1)
    set_seed(config.seed)
    generator = build_generator(config)
    total_steps = config.max_steps
    # Periodic evaluation sets for training curves: fresh batches from the
    # train split (held-out from the training stream only by seed offset) and
    # from the held-out test split.
    train_eval_batches = sample_batches(
        generator, config, "train", config.num_eval // config.batch_size, device,
        batch_offset=1_000_000,
    )
    test_eval_batches = sample_batches(
        generator, config, "test", config.num_eval // config.batch_size, device
    )
    model = build_model(config, variant.attention_type, device)
    step_fn = make_step_fn(
        variant.lambda_contrastive,
        config.temperature,
        config.contrastive_representation,
        match_position=config.positive_match == "same_position",
    )
    eval_step = make_eval_step_fn()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, total_steps)

    run_name = f"{variant.name}_{config.contrastive_representation}"
    run_context = (
        tracking.start_run(run_name=run_name) if config.track else nullcontext()
    )
    with run_context:
        if config.track:
            tracking.log_params(
                {
                    "attention_type": variant.attention_type,
                    "lambda_contrastive": variant.lambda_contrastive,
                    "temperature": config.temperature,
                    "contrastive_representation": config.contrastive_representation,
                    "positive_match": config.positive_match,
                    "task": config.task,
                    "max_steps": config.max_steps,
                    "num_eval": config.num_eval,
                    "batch_size": config.batch_size,
                    "seq_len": config.seq_len,
                    "frac_test": config.frac_test,
                    "frac_ood_conj": config.frac_ood_conj,
                    "hidden_dim": config.hidden_dim,
                    "qk_head_dim": config.qk_head_dim,
                    "v_head_dim": config.v_head_dim,
                    "ffn_dim": config.ffn_dim,
                    "learning_rate": config.learning_rate,
                    "min_learning_rate": config.min_learning_rate,
                    "warmup_steps": config.warmup_steps,
                    "weight_decay": config.weight_decay,
                    "use_scheduler": config.use_scheduler,
                    "eval_every_steps": config.eval_every_steps,
                    "record_every_steps": config.record_every_steps,
                    "multiterm_num_terms": config.multiterm_num_terms,
                    "multiterm_term_temperature": config.multiterm_term_temperature,
                    "multiterm_gate_mode": config.multiterm_gate_mode,
                    "seed": config.seed,
                }
            )

        eval_every_steps = min(config.eval_every_steps, total_steps)
        record_every_steps = min(config.record_every_steps, total_steps)
        result = fit_steps(
            model,
            train_batch_stream(generator, config, device, total_steps),
            step_fn,
            max_steps=total_steps,
            eval_data={"train": train_eval_batches, "test": test_eval_batches},
            eval_fn=eval_step,
            metric_for_best="test_mse",
            higher_is_better=False,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            seed=config.seed,
            eval_every_steps=eval_every_steps,
            record_every_steps=record_every_steps,
            log_every_steps=record_every_steps,
            track=False,
            # Per-batch bars would interleave unreadably across concurrent
            # workers, so they run bar-free and identify their summary lines
            # with the variant's run name instead.
            progress=not config.quiet and not parallel,
            verbose=not config.quiet,
            log_prefix=run_name if parallel else None,
        )
        if result.best_state_dict is not None:
            model.load_state_dict(result.best_state_dict)

        gate_coefficients = None
        if variant.attention_type == "multiterm":
            reference = torch.empty(1, dtype=torch.float64, device=device)
            gate_coefficients = [
                layer.attention._term_coefficients(reference).detach().cpu().tolist()
                for layer in model.layers
            ]

        output_dir.mkdir(parents=True, exist_ok=True)
        if config.plot and result.history:
            figure = plot_training_curves(
                result.history, run_name, lambda_contrastive=variant.lambda_contrastive
            )
            figure_path = output_dir / f"{run_name}.png"
            figure.savefig(figure_path, dpi=150)
            plt.close(figure)
            if config.track:
                tracking.log_artifact(figure_path)

        figures = []
        if config.pca_samples > 0:
            # Fresh held-out batches for the post-training latent-code views;
            # the best checkpoint is already loaded and the generator is
            # seeded, so the sampled examples are reproducible.
            pca_batches = sample_batches(
                generator, config, "test", config.pca_samples // config.batch_size,
                device, batch_offset=2_000_000,
            )
            pca_figure, tsne_figure = plot_attention_pca(
                model, pca_batches, config.pca_samples, run_name, seed=config.seed
            )
            for suffix, figure in (("pca", pca_figure), ("tsne", tsne_figure)):
                figure_path = output_dir / f"{run_name}.{suffix}.png"
                figure.savefig(figure_path, dpi=150)
                plt.close(figure)
                figures.append(figure_path)
                if config.track:
                    tracking.log_artifact(figure_path)

        metrics = {}
        for split in _SPLITS:
            split_metrics = evaluate_split(
                model, generator, config, split, device, variant.lambda_contrastive
            )
            for key, value in split_metrics.items():
                metrics[f"{split}_{key}"] = value
        metrics["train_loss"] = result.history[-1].train_loss if result.history else float("nan")
        metrics["max_steps"] = config.max_steps
        metrics["attention_type"] = variant.attention_type
        if gate_coefficients is not None:
            metrics["gate_coefficients"] = gate_coefficients
        metrics["lambda_contrastive"] = variant.lambda_contrastive
        metrics["contrastive_representation"] = config.contrastive_representation
        metrics["positive_match"] = config.positive_match
        metrics["run_name"] = run_name
        metrics["run_id"] = run_id
        metrics["run_dir"] = str(output_dir)

        if config.track:
            tracking.log_metrics(_loggable(metrics))

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{run_name}.json").open("w") as stream:
        json.dump(metrics, stream, indent=2, sort_keys=True)
    if config.save_history and result.history:
        _write_history(result.history, output_dir / f"{run_name}.history.jsonl")
    return metrics


def _variant_worker(payload):
    """Run one variant in a (spawned) worker process and return its metrics.

    Payload: (config, variant, device_string, output_dir_string, run_id). The
    worker resolves the device itself and seeds exactly as the sequential path
    does, so per-variant results do not depend on scheduling order.
    """
    config, variant, device_str, output_dir_str, run_id = payload
    device = resolve_device(device_str)
    return run_variant(
        config, variant, device, Path(output_dir_str), run_id=run_id,
        parallel=True,
    )


def run_experiment(config: ExperimentConfig) -> List[dict]:
    """Run all four variants and return their metrics in variant order.

    Each invocation gets a fresh UUID-named directory under the configured
    output directory, so repeated runs never overwrite or interleave files.
    """
    device = resolve_device(config.device)
    run_id = uuid.uuid4().hex
    output_dir = Path(config.output_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist the fully resolved configuration (post_init-derived fields filled
    # in) before training, so even a crashed invocation leaves its config.
    config_record = asdict(config)
    config_record["task_spec"] = config.task_spec
    with (output_dir / "config.json").open("w") as stream:
        json.dump(config_record, stream, indent=2, sort_keys=True)
    print(f"Run {run_id} -> {output_dir}", flush=True)
    variants = config.variants()
    if config.max_parallel_variants <= 1:
        metrics = [
            run_variant(config, variant, device, output_dir, run_id=run_id)
            for variant in variants
        ]
    else:
        # Concurrent variant training: one spawned worker process per variant
        # (the spawn start method is the CUDA-safe choice; workers resolve the
        # device and seed themselves). A worker failure propagates here and
        # aborts the invocation before summary.json is written.
        import multiprocessing as mp

        worker_count = min(config.max_parallel_variants, len(variants))
        payloads = [
            (config, variant, config.device, str(output_dir), run_id)
            for variant in variants
        ]
        print(
            f"Training {len(variants)} variants with {worker_count} workers",
            flush=True,
        )
        context = mp.get_context("spawn")
        with context.Pool(processes=worker_count) as pool:
            metrics = pool.map(_variant_worker, payloads, chunksize=1)
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(metrics, stream, indent=2, sort_keys=True)
    return metrics