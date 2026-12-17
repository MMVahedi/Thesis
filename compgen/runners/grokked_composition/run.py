"""Orchestration for the GrokkedTransformer composition experiment.

Composes the composition generator/reader, native composition causal decoder,
combined contrastive loss, step-based training engine, and tracking layer.  One
invocation creates a fresh UUID-named result directory containing the resolved
config, per-variant metrics/history/predictions/checkpoints, and an aggregate
summary.
"""

from __future__ import annotations

import json
import logging
import os
import random
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
logging.getLogger("mlflow").setLevel(logging.WARNING)

from compgen import tracking
from compgen.datasets.generators.composition import (
    CompositionConfig as DatasetCompositionConfig,
    CompositionGenerator,
)
from compgen.datasets.torch_datasets.composition import (
    CompositionDataset,
    make_composition_collate_fn,
)
from compgen.models import (
    AttentionArchitecture,
    CompositionConfig as ModelCompositionConfig,
    build_model,
)
from compgen.models.initialization import DefaultInitializer, GPT2Initializer
from compgen.runners.grokked_composition.config import (
    ExperimentConfig,
    Variant,
    resolve_config_dict,
)
from compgen.runners.grokked_composition.step import (
    greedy_generate_examples,
    make_eval_step_fn,
    make_step_fn,
)
from compgen.training import fit_steps, to_device

PROBE_TYPES = (
    "id_atomic",
    "ood_atomic",
    "train_inferred",
    "test_inferred_iid",
    "test_inferred_ood",
)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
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


def _dataset_config(config: ExperimentConfig) -> DatasetCompositionConfig:
    return DatasetCompositionConfig(
        num_entities=config.num_entities,
        num_relations=config.num_relations,
        out_degree=config.out_degree,
        ood_atomic_ratio=config.ood_atomic_ratio,
        test_size=config.test_size,
        phi=(config.phi,),
        num_hops=config.num_hops,
        seed=config.dataset_seed,
    )


def resolve_dataset_dir(config: ExperimentConfig) -> Path:
    if config.dataset_dir is not None:
        return Path(config.dataset_dir)
    ds_config = _dataset_config(config)
    return Path(config.data_dir) / CompositionGenerator.dataset_dir_name(
        ds_config, config.phi
    )


def ensure_dataset(config: ExperimentConfig) -> Path:
    if config.generate_data:
        CompositionGenerator(_dataset_config(config)).save(config.data_dir)
    dataset_dir = resolve_dataset_dir(config)
    for name in ("train.jsonl", "valid.jsonl", "test.jsonl", "vocab.json"):
        if not (dataset_dir / name).exists():
            raise FileNotFoundError(
                f"Missing composition dataset file {dataset_dir / name}; "
                "generate data or point dataset_dir at a generated directory"
            )
    return dataset_dir


def load_datasets(config: ExperimentConfig):
    dataset_dir = ensure_dataset(config)
    kwargs = dict(
        reserved_base_vocab_size=(
            config.reserved_base_vocab_size if config.add_tokens else 0
        ),
        vocab_padding_multiple=config.vocab_padding_multiple,
    )
    train_ds = CompositionDataset(str(dataset_dir / "train.jsonl"), **kwargs)
    valid_ds = CompositionDataset(str(dataset_dir / "valid.jsonl"), **kwargs)
    test_ds = CompositionDataset(str(dataset_dir / "test.jsonl"), **kwargs)
    for split_name, ds in (("valid", valid_ds), ("test", test_ds)):
        if ds.vocab_size != train_ds.vocab_size or ds.pad_id != train_ds.pad_id:
            raise ValueError(f"{split_name} split vocabulary layout differs from train")
    return train_ds, valid_ds, test_ds


def _make_loader(dataset, batch_size, collate_fn, shuffle=False, seed=None):
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        drop_last=False,
        generator=generator,
    )


def build_loaders(config: ExperimentConfig, train_ds, valid_ds, test_ds):
    collate_fn = make_composition_collate_fn(
        train_ds.pad_id, max_length=config.block_size, ignore_index=-100
    )
    train_loader = _make_loader(
        train_ds, config.batch_size, collate_fn, shuffle=True, seed=config.seed
    )
    eval_sets: Dict[str, DataLoader] = {
        "valid": _make_loader(
            valid_ds, config.eval_batch_size, collate_fn, shuffle=False
        )
    }
    for probe_type in PROBE_TYPES:
        indices = [
            index
            for index, record in enumerate(test_ds.examples)
            if record.get("type") == probe_type
        ]
        if not indices:
            continue
        subset = Subset(test_ds, indices)
        eval_sets[f"test_{probe_type}"] = _make_loader(
            subset, config.eval_batch_size, collate_fn, shuffle=False
        )
    return train_loader, eval_sets, collate_fn


def build_variant_model(
    config: ExperimentConfig,
    variant: Variant,
    vocab_size: int,
    dataset: CompositionDataset,
    device: torch.device,
) -> torch.nn.Module:
    id_relation_ids: Tuple[int, ...] = ()
    if config.relation_mean_shift:
        id_relation_ids = tuple(
            token_id
            for token, token_id in dataset.token_to_id.items()
            if token.startswith("<r_")
        )
    model_config = ModelCompositionConfig(
        vocab_size=vocab_size,
        block_size=config.block_size,
        reserved_base_vocab_size=config.reserved_base_vocab_size,
        vocab_padding_multiple=config.vocab_padding_multiple,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        qk_head_dim=config.qk_head_dim,
        v_head_dim=config.v_head_dim,
        attention=variant.attention,
        ffn_dim=config.ffn_dim,
        dropout_rate=config.dropout_rate,
        use_norm=config.use_norm,
        no_mlp=config.no_mlp,
        share_mlp=config.share_mlp,
        add_recurrence=config.add_recurrence,
        re_embed=config.re_embed,
        re_embed_temp=config.re_embed_temp,
        add_memory=config.add_memory,
        memory_dim=config.memory_dim,
        relation_mean_shift=config.relation_mean_shift,
        id_relation_ids=id_relation_ids,
        ood_relation_ids=tuple(config.ood_relation_ids),
        initializer=GPT2Initializer if config.init_weights else DefaultInitializer,
    )
    model = build_model(model_config)
    model.to(device=device, dtype=torch.float32)
    return model


def build_optimizer(model: torch.nn.Module, config: ExperimentConfig):
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def build_scheduler(optimizer, config: ExperimentConfig):
    if config.scheduler == "constant_schedule_with_warmup" and config.warmup_steps > 0:
        def lr_lambda(step: int) -> float:
            return min(1.0, float(step + 1) / float(config.warmup_steps))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return None


def build_grad_scaler(config: ExperimentConfig, device: torch.device):
    if not (config.fp16 and device.type == "cuda"):
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


def _evaluate_loader(model, loader, eval_step) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = {}
    loss_sum = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            loss, metrics = eval_step(model, batch)
            loss_sum += float(loss.detach())
            count += 1
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + float(value)
    result = {"loss": loss_sum / max(count, 1)}
    result.update({key: value / max(count, 1) for key, value in sums.items()})
    return result


def _write_history(history, path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in history:
            row = {
                "step": record.step,
                "train_loss": record.train_loss,
            }
            row.update({f"train_{k}": v for k, v in record.train_metrics.items()})
            if record.eval_metrics is not None:
                row.update(record.eval_metrics)
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def run_variant(
    config: ExperimentConfig,
    variant: Variant,
    device: torch.device,
    train_ds: CompositionDataset,
    valid_ds: CompositionDataset,
    test_ds: CompositionDataset,
    train_loader,
    eval_sets: Dict[str, DataLoader],
    output_dir: Path,
    run_id: str,
) -> dict:
    set_seed(config.seed)
    variant_dir = output_dir / variant.name
    checkpoint_dir = variant_dir / "checkpoints"
    variant_dir.mkdir(parents=True, exist_ok=True)

    model = build_variant_model(config, variant, train_ds.vocab_size, train_ds, device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    grad_scaler = build_grad_scaler(config, device)
    step_fn = make_step_fn(variant, config, device)
    greedy_eval = config.predict_during_training
    # Every split shares the same token vocabulary; test_ds supplies the
    # encode/decode map for greedy evaluation on any split.
    eval_step = make_eval_step_fn(test_ds, config, device, greedy=greedy_eval)

    result = fit_steps(
        model,
        train_loader,
        step_fn,
        max_steps=config.max_steps,
        eval_data=eval_sets if config.evaluate_during_training else None,
        eval_fn=eval_step,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        grad_clip=config.max_grad_norm,
        grad_scaler=grad_scaler,
        seed=config.seed,
        eval_every_steps=(
            config.eval_every_steps
            if config.evaluate_during_training and config.eval_every_steps > 0
            else None
        ),
        metric_for_best="valid_accuracy",
        higher_is_better=True,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every_steps=config.save_step or None,
        dense_checkpoint_interval=config.save_step_dense_interval or None,
        dense_checkpoint_until=config.save_step_dense or None,
        save_optimizer_state=True,
        record_every_steps=config.record_every_steps,
        log_every_steps=config.log_every_steps,
        track=config.track,
        run_name=variant.name,
        tracking_uri=config.tracking_uri,
        params={
            "attention": variant.attention.name,
            "lambda_contrastive": variant.lambda_contrastive,
            "contrastive_representation": variant.contrastive_representation,
            "temperature": variant.temperature,
            "positive_match": variant.positive_match,
            "dataset_dir": str(resolve_dataset_dir(config)),
            "hidden_dim": config.hidden_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "batch_size": config.batch_size,
            "seed": config.seed,
            "num_hops": config.num_hops,
        },
        progress=config.progress and not config.quiet,
        verbose=not config.quiet,
        log_prefix=variant.name,
    )
    if result.best_state_dict is not None:
        model.load_state_dict(result.best_state_dict)

    final_metrics: Dict[str, float] = {}
    for name, loader in eval_sets.items():
        split_ds = test_ds if name.startswith("test_") else valid_ds
        eval_fn = make_eval_step_fn(split_ds, config, device, greedy=greedy_eval)
        split_metrics = _evaluate_loader(model, loader, eval_fn)
        for key, value in split_metrics.items():
            final_metrics[f"{name}_{key}"] = value
    if result.history:
        last = result.history[-1]
        final_metrics["train_loss"] = last.train_loss
        final_metrics["train_token_accuracy"] = last.train_metrics.get(
            "token_accuracy", float("nan")
        )
    final_metrics["attention"] = variant.attention.name
    final_metrics["lambda_contrastive"] = variant.lambda_contrastive
    final_metrics["contrastive_representation"] = variant.contrastive_representation
    final_metrics["temperature"] = variant.temperature
    final_metrics["positive_match"] = variant.positive_match
    final_metrics["best_step"] = result.best_step if result.best_step is not None else -1
    final_metrics["best_metric"] = (
        result.best_metric if result.best_metric is not None else float("nan")
    )
    final_metrics["steps"] = result.steps
    final_metrics["variant"] = variant.name
    final_metrics["run_id"] = run_id
    final_metrics["run_dir"] = str(output_dir)
    final_metrics["variant_dir"] = str(variant_dir)

    predictions = []
    if config.predict_during_training:
        predictions = greedy_generate_examples(
            model,
            test_ds,
            test_ds.examples,
            device,
            config.block_size,
            fp16=config.fp16,
            batch_size=config.eval_batch_size,
        )
        by_type: Dict[str, List[bool]] = {}
        for item in predictions:
            by_type.setdefault(item["type"], []).append(bool(item["correct"]))
        for probe_type, values in by_type.items():
            final_metrics[f"test_{probe_type}_accuracy"] = float(
                sum(values) / max(len(values), 1)
            )

    metrics_path = variant_dir / "metrics.json"
    history_path = variant_dir / "history.jsonl"
    predictions_path = variant_dir / "predictions.json"
    metrics_record = dict(final_metrics)
    metrics_record["history"] = [
        {
            "step": record.step,
            "train_loss": record.train_loss,
            "train_metrics": record.train_metrics,
            "eval_metrics": record.eval_metrics,
        }
        for record in result.history
    ]
    metrics_record["evaluations"] = result.evaluations
    metrics_record["checkpoint_paths"] = result.checkpoint_paths
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(metrics_record, stream, indent=2, sort_keys=True)
    if config.save_history:
        _write_history(result.history, history_path)
    if config.predict_during_training:
        with predictions_path.open("w", encoding="utf-8") as stream:
            json.dump(predictions, stream, indent=2)

    if config.track:
        with tracking.start_run(run_name=f"{variant.name}_artifacts"):
            tracking.log_metrics(
                {k: float(v) for k, v in final_metrics.items()
                 if isinstance(v, (int, float))}
            )
            for path in (metrics_path, history_path, predictions_path):
                if path.exists():
                    tracking.log_artifact(path)
    return {"name": variant.name, **final_metrics}


def run_experiment(config: ExperimentConfig) -> List[dict]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    run_id = uuid.uuid4().hex
    output_dir = Path(config.output_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(resolve_config_dict(config), stream, indent=2, sort_keys=True)
    print(f"Run {run_id} -> {output_dir}", flush=True)

    train_ds, valid_ds, test_ds = load_datasets(config)
    train_loader, eval_sets, _ = build_loaders(config, train_ds, valid_ds, test_ds)

    summary: List[dict] = []
    for variant in config.variants:
        print(f"Running variant {variant.name}", flush=True)
        summary.append(
            run_variant(
                config, variant, device, train_ds, valid_ds, test_ds,
                train_loader, eval_sets, output_dir, run_id,
            )
        )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
    return summary
