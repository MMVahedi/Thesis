"""Orchestration for the fuzzy-logic four-model contrastive experiment.

Builds the on-the-fly dataset and each model variant, trains through
``compgen.training.fit``, evaluates the reference splits, writes a per-variant
metrics JSON, and records each run through ``compgen.tracking``. After
evaluation each variant also gets post-training PCA and t-SNE figures of the
final layer's response-token attention code (see ``pca.py``; aligned with the
reference "Attention as a Hypernetwork" latent-code analysis), gated by
``pca_samples``.

The schedule is stepped once per epoch by the training engine (see the change's
design.md): the reference's per-step warmup/cosine schedule is approximated at
epoch granularity, which is immaterial for the small single-epoch default.
"""

import json
import logging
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
from compgen.models.attentions import LinearAttention, SoftmaxAttention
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
from compgen.training import fit

_SPLITS = ("train", "test", "id", "ood")

# Experiment-local label -> concrete attention class. The model layer has no
# registry; this runnable experiment constructs attention objects here. Only the
# architectures this study compares are listed.
_ATTENTION_BY_LABEL = {
    "softmax": SoftmaxAttention,
    "linear": LinearAttention,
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
        config.num_variables, config.num_terms, seed=config.seed
    )


def sample_batches(generator, config, split, count, device, batch_offset: int = 0):
    return [
        generator.sample(
            config.batch_size, config.seq_len, split, batch_offset + index, device
        )
        for index in range(count)
    ]


def build_model(config: ExperimentConfig, attention_type: str, device) -> FuzzyLogicModel:
    # Experiment-local composition: construct the attention and feed-forward
    # modules here (this study varies the attention architecture and wants the
    # model placed on the run device) and hand them to the task model.
    attention_cls = _ATTENTION_BY_LABEL[attention_type]
    attention = attention_cls(
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        qk_head_dim=config.qk_head_dim,
        v_head_dim=config.v_head_dim,
        dtype=torch.float64,
        device=str(device),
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
    # Ideally weight decay is applied selectively: 1-D parameters (biases and
    # LayerNorm gains) are left undecayed, since shrinking a bias or a norm
    # gain toward zero is not regularization we want, while >=2-D weight
    # matrices are decayed. AdamW is used precisely because it decouples the
    # decay from the gradient update, which is what makes a per-group
    # `weight_decay` behave as intended. This split is kept here for reference
    # but is currently NOT used: we decay every parameter uniformly for now.
    # decay, no_decay = [], []
    # for parameter in model.parameters():
    #     (no_decay if parameter.ndim == 1 else decay).append(parameter)

    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def build_scheduler(optimizer, config: ExperimentConfig):
    """Cosine LR decay; only constructed when ``config.use_scheduler`` is True."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(config.epochs, 1), eta_min=config.min_learning_rate
    )


def evaluate_split(model, generator, config, split, device, lambda_contrastive) -> dict:
    """Regression + contrastive metrics for one split, mirroring the reference."""
    model.eval()
    match_position = config.positive_match == "same_position"
    steps = config.num_eval // config.batch_size
    totals = {
        "mse": 0.0,
        "mae": 0.0,
        "r2": 0.0,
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
            seen += error.numel()
            totals["mse"] += float(error.square().sum())
            totals["mae"] += float(error.abs().sum())
            totals["r2"] += float(
                (1.0 - error.square() / batch.base_mse.clamp_min(1e-12)).sum()
            )
            totals["within_005_accuracy"] += float((error.abs() <= 0.05).sum())
            totals["contrastive_loss"] += float(output.contrastive_loss)
            totals["avg_positive_partners"] += float(output.average_positives)

    metrics = {
        "mse": totals["mse"] / seen,
        "mae": totals["mae"] / seen,
        "r2": totals["r2"] / seen,
        "within_005_accuracy": totals["within_005_accuracy"] / seen,
        "contrastive_loss": totals["contrastive_loss"] / steps,
        "avg_positive_partners": totals["avg_positive_partners"] / steps,
    }
    return metrics


def _loggable(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


def _write_history(history, path: Path) -> None:
    """Write the per-epoch training history as one JSON object per line.

    Each line carries the epoch index, the epoch's mean training loss, the
    training step metrics, and (when present) that epoch's evaluation metrics.
    """
    with path.open("w") as stream:
        for record in history:
            row = {"epoch": record.epoch, "train_loss": record.train_loss}
            row.update(record.train_metrics)
            if record.eval_metrics is not None:
                row.update({f"eval_{key}": value for key, value in record.eval_metrics.items()})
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
    train_batches = sample_batches(
        generator, config, "train", config.num_train // config.batch_size, device
    )
    # Per-epoch evaluation sets for the training curves: fresh batches from the
    # train split (held-out from training sampling only by seed offset) and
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
    # Fixed learning rate by default; the cosine schedule is opt-in.
    scheduler = build_scheduler(optimizer, config) if config.use_scheduler else None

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
                    "num_train": config.num_train,
                    "num_eval": config.num_eval,
                    "batch_size": config.batch_size,
                    "epochs": config.epochs,
                    "seq_len": config.seq_len,
                    "learning_rate": config.learning_rate,
                    "weight_decay": config.weight_decay,
                    "use_scheduler": config.use_scheduler,
                    "seed": config.seed,
                }
            )

        result = fit(
            model,
            train_batches,
            step_fn,
            eval_data={"train": train_eval_batches, "test": test_eval_batches},
            eval_fn=eval_step,
            metric_for_best="test_mse",
            higher_is_better=False,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=config.epochs,
            device=device,
            seed=config.seed,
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
        metrics["attention_type"] = variant.attention_type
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