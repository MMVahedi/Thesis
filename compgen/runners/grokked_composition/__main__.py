"""CLI entry point for the GrokkedTransformer composition experiment.

Run ``python -m compgen.runners.grokked_composition --preset smoke`` for a tiny
end-to-end verification or omit ``--preset smoke`` for the paper-scale default.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import List, Optional

from compgen.models import AttentionArchitecture
from compgen.runners.grokked_composition.config import (
    CONTRASTIVE_REPRESENTATIONS,
    POSITIVE_MATCH_MODES,
    SCHEDULERS,
    ExperimentConfig,
    Variant,
    paper_config,
    smoke_config,
)
from compgen.runners.grokked_composition.run import run_experiment

_ATTENTION_BY_NAME = {
    attention.name.lower(): attention for attention in AttentionArchitecture
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the GrokkedTransformer composition baseline or "
        "attention/contrastive method comparison."
    )
    parser.add_argument("--preset", choices=("paper", "smoke"), default="paper")
    for name, typ in (
        ("data-dir", str),
        ("dataset-dir", str),
        ("phi", float),
        ("num-hops", int),
        ("num-entities", int),
        ("num-relations", int),
        ("out-degree", int),
        ("ood-atomic-ratio", float),
        ("test-size", int),
        ("dataset-seed", int),
        ("reserved-base-vocab-size", int),
        ("vocab-padding-multiple", int),
        ("block-size", int),
        ("hidden-dim", int),
        ("num-layers", int),
        ("num-heads", int),
        ("qk-head-dim", int),
        ("v-head-dim", int),
        ("ffn-dim", int),
        ("dropout-rate", float),
        ("re-embed-temp", float),
        ("memory-dim", int),
        ("max-steps", int),
        ("batch-size", int),
        ("eval-batch-size", int),
        ("learning-rate", float),
        ("weight-decay", float),
        ("warmup-steps", int),
        ("scheduler", str),
        ("max-grad-norm", float),
        ("save-step", int),
        ("save-step-dense", int),
        ("save-step-dense-interval", int),
        ("eval-every-steps", int),
        ("record-every-steps", int),
        ("log-every-steps", int),
        ("seed", int),
        ("device", str),
        ("output-dir", str),
        ("tracking-uri", str),
        ("contrastive-representation", str),
        ("temperature", float),
        ("positive-match", str),
    ):
        parser.add_argument(f"--{name}", type=typ, default=None)
    parser.add_argument("--attention-types", nargs="+", default=None)
    parser.add_argument("--contrastive-lambdas", nargs="+", type=float, default=None)
    for flag_name, field_name in (
        ("no-mlp", "no_mlp"),
        ("share-mlp", "share_mlp"),
        ("add-recurrence", "add_recurrence"),
        ("re-embed", "re_embed"),
        ("add-memory", "add_memory"),
        ("relation-mean-shift", "relation_mean_shift"),
        ("no-norm", None),
        ("no-init-weights", None),
        ("no-add-tokens", None),
        ("no-fp16", None),
        ("no-evaluate", None),
        ("no-predict", None),
        ("no-track", None),
        ("track", None),
        ("no-generate-data", None),
        ("quiet", None),
        ("progress", None),
    ):
        parser.add_argument(f"--{flag_name}", action="store_true", default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    base = smoke_config() if args.preset == "smoke" else paper_config()
    updates = {}

    simple = {
        "data_dir": args.data_dir,
        "dataset_dir": args.dataset_dir,
        "phi": args.phi,
        "num_hops": args.num_hops,
        "num_entities": args.num_entities,
        "num_relations": args.num_relations,
        "out_degree": args.out_degree,
        "ood_atomic_ratio": args.ood_atomic_ratio,
        "test_size": args.test_size,
        "dataset_seed": args.dataset_seed,
        "reserved_base_vocab_size": args.reserved_base_vocab_size,
        "vocab_padding_multiple": args.vocab_padding_multiple,
        "block_size": args.block_size,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "qk_head_dim": args.qk_head_dim,
        "v_head_dim": args.v_head_dim,
        "ffn_dim": args.ffn_dim,
        "dropout_rate": args.dropout_rate,
        "re_embed_temp": args.re_embed_temp,
        "memory_dim": args.memory_dim,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "scheduler": args.scheduler,
        "max_grad_norm": args.max_grad_norm,
        "save_step": args.save_step,
        "save_step_dense": args.save_step_dense,
        "save_step_dense_interval": args.save_step_dense_interval,
        "eval_every_steps": args.eval_every_steps,
        "record_every_steps": args.record_every_steps,
        "log_every_steps": args.log_every_steps,
        "seed": args.seed,
        "device": args.device,
        "output_dir": args.output_dir,
        "tracking_uri": args.tracking_uri,
    }
    for field_name, value in simple.items():
        if value is not None:
            updates[field_name] = value

    if args.no_mlp:
        updates["no_mlp"] = True
    if args.share_mlp:
        updates["share_mlp"] = True
    if args.add_recurrence:
        updates["add_recurrence"] = True
    if args.re_embed:
        updates["re_embed"] = True
    if args.add_memory:
        updates["add_memory"] = True
    if args.relation_mean_shift:
        updates["relation_mean_shift"] = True
    if args.no_norm:
        updates["use_norm"] = False
    if args.no_init_weights:
        updates["init_weights"] = False
    if args.no_add_tokens:
        updates["add_tokens"] = False
    if args.no_fp16:
        updates["fp16"] = False
    if args.no_evaluate:
        updates["evaluate_during_training"] = False
    if args.no_predict:
        updates["predict_during_training"] = False
    if args.no_track:
        updates["track"] = False
    if args.track:
        updates["track"] = True
    if args.no_generate_data:
        updates["generate_data"] = False
        if "dataset_dir" not in updates and base.dataset_dir is None:
            from compgen.runners.grokked_composition.run import resolve_dataset_dir
            updates["dataset_dir"] = str(
                resolve_dataset_dir(replace(base, **updates))
            )
    if args.quiet:
        updates["quiet"] = True
    if args.progress:
        updates["progress"] = True

    if updates.get("dataset_dir") is not None and "generate_data" not in updates:
        updates["generate_data"] = False

    attention_names = args.attention_types
    if attention_names is not None:
        attention_names = [
            name for value in attention_names for name in value.split(",")
        ]
    lambdas = args.contrastive_lambdas
    if lambdas is not None:
        lambdas = [
            float(value) for item in lambdas for value in str(item).split(",")
        ]
    if attention_names is not None or lambdas is not None or any(
        value is not None for value in (
            args.contrastive_representation, args.temperature, args.positive_match
        )
    ):
        attention_names = attention_names or ["softmax"]
        lambdas = lambdas if lambdas is not None else [0.0]
        representation = args.contrastive_representation or "code"
        temperature = args.temperature if args.temperature is not None else 1.0
        positive_match = args.positive_match or "any"
        variants = []
        for attention_name in attention_names:
            if attention_name not in _ATTENTION_BY_NAME:
                raise SystemExit(
                    f"Unknown attention type {attention_name!r}; choose from "
                    f"{sorted(_ATTENTION_BY_NAME)}"
                )
            for lambda_value in lambdas:
                variants.append(
                    Variant(
                        attention=_ATTENTION_BY_NAME[attention_name],
                        lambda_contrastive=lambda_value,
                        contrastive_representation=representation,
                        temperature=temperature,
                        positive_match=positive_match,
                    )
                )
        updates["variants"] = tuple(variants)

    return replace(base, **updates)


def main(argv: Optional[List[str]] = None) -> List[dict]:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    results = run_experiment(config)
    for result in results:
        print(
            f"{result['name']}: steps={result.get('steps')} "
            f"valid_loss={result.get('valid_loss', float('nan')):.4f} "
            f"valid_accuracy={result.get('valid_accuracy', float('nan')):.4f}"
        )
    print(f"Wrote {len(results)} variant result(s) under {config.output_dir}")
    return results


if __name__ == "__main__":
    main()
