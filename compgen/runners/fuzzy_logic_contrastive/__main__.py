"""Command-line entry point for the fuzzy-logic four-model contrastive experiment.

Run with::

    python -m compgen.runners.fuzzy_logic_contrastive

All fields of :class:`~compgen.runners.fuzzy_logic_contrastive.config.ExperimentConfig`
that shape a run are exposed as flags; the reference defaults are used when
omitted.
``--positive-match`` selects how term identity defines positive pairs in the
contrastive loss: ``any`` (default) counts pairs sharing at least one term at
any position, ``same_position`` requires a shared term at the same column index
of the term-identifier sequence.
"""

import argparse
from typing import List, Optional

from compgen.runners.fuzzy_logic_contrastive.config import (
    CONTRASTIVE_REPRESENTATIONS,
    ExperimentConfig,
    POSITIVE_MATCH_MODES,
    TERM_GATING_MODES,
)
from compgen.runners.fuzzy_logic_contrastive.run import run_experiment


def build_parser() -> argparse.ArgumentParser:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Compare softmax and linear attention, with and without the "
        "response-token attention-code contrastive term, on the fuzzy-logic task.",
    )
    parser.add_argument("--task", default=defaults.task)
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument("--num-eval", type=int, default=defaults.num_eval)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument(
        "--lambda-contrastive", type=float, default=defaults.lambda_contrastive
    )
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument(
        "--contrastive-representation",
        choices=CONTRASTIVE_REPRESENTATIONS,
        default=defaults.contrastive_representation,
        help="final-layer attention reduction for the contrastive term "
        "(default: code)",
    )
    parser.add_argument(
        "--positive-match",
        choices=POSITIVE_MATCH_MODES,
        default=defaults.positive_match,
        help="how term identity defines positive pairs: 'any' shares at least "
        "one term at any position, 'same_position' requires a shared term at "
        "the same column index (default: any)",
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument(
        "--eval-every-steps", type=int, default=defaults.eval_every_steps
    )
    parser.add_argument(
        "--record-every-steps", type=int, default=defaults.record_every_steps
    )
    parser.add_argument(
        "--attention-types",
        nargs="+",
        default=list(defaults.attention_types),
        help="attention architectures to compare (default: softmax linear)",
    )
    parser.add_argument(
        "--pca-samples",
        type=int,
        default=defaults.pca_samples,
        help="number of held-out samples for the post-training PCA/t-SNE "
        "figures of the response-token attention code (0 disables; "
        "default: 256)",
    )
    parser.add_argument("--seq-len", type=int, default=defaults.seq_len)
    parser.add_argument("--frac-test", type=float, default=defaults.frac_test)
    parser.add_argument(
        "--frac-ood-conj", type=float, default=defaults.frac_ood_conj
    )
    parser.add_argument(
        "--multiterm-num-terms", type=int, default=defaults.multiterm_num_terms
    )
    parser.add_argument(
        "--multiterm-term-temperature",
        type=float,
        default=defaults.multiterm_term_temperature,
    )
    parser.add_argument(
        "--multiterm-gate-mode",
        choices=TERM_GATING_MODES,
        default=defaults.multiterm_gate_mode,
    )
    parser.add_argument("--num-heads", type=int, default=defaults.num_heads)
    parser.add_argument("--num-layers", type=int, default=defaults.num_layers)
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="disable logging runs through compgen.tracking",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="skip saving the per-variant training-curve figures",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="disable the training progress bar and summary lines",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=defaults.max_parallel_variants,
        help="maximum number of model variants trained simultaneously "
        "(default: 1, sequential)",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        task=args.task,
        max_steps=args.max_steps,
        num_eval=args.num_eval,
        batch_size=args.batch_size,
        lambda_contrastive=args.lambda_contrastive,
        temperature=args.temperature,
        contrastive_representation=args.contrastive_representation,
        positive_match=args.positive_match,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        eval_every_steps=args.eval_every_steps,
        record_every_steps=args.record_every_steps,
        attention_types=tuple(args.attention_types),
        track=not args.no_track,
        plot=not args.no_plots,
        quiet=args.quiet,
        max_parallel_variants=args.parallel,
        pca_samples=args.pca_samples,
        seq_len=args.seq_len,
        frac_test=args.frac_test,
        frac_ood_conj=args.frac_ood_conj,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        multiterm_num_terms=args.multiterm_num_terms,
        multiterm_term_temperature=args.multiterm_term_temperature,
        multiterm_gate_mode=args.multiterm_gate_mode,
    )


def main(argv: Optional[List[str]] = None) -> List[dict]:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    results = run_experiment(config)
    for result in results:
        print(
            f"{result['run_name']}: "
            f"test_mse={result['test_mse']:.4f} "
            f"test_r2={result['test_r2']:.4f} "
            f"ood_mse={result['ood_mse']:.4f} "
            f"contrastive={result['test_contrastive_loss']:.4f}"
        )
    run_dir = results[0].get("run_dir") if results else None
    print(f"Wrote {len(results)} result records under {run_dir or config.output_dir}")
    return results


if __name__ == "__main__":
    main()