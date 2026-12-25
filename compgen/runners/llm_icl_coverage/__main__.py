"""CLI entry point for the LLM in-context coverage experiment.

Run ``python -m compgen.runners.llm_icl_coverage --preset smoke --mock-endpoint``
for a tiny offline end-to-end verification, or configure a real
OpenAI-compatible endpoint through the flags and the API-key environment
variable (default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

from compgen.datasets.generators.icl_composition import ICLTaskStructure
from compgen.runners.llm_icl_coverage.client import CredentialError
from compgen.runners.llm_icl_coverage.config import (
    ICLAnswerFormat,
    ExperimentConfig,
    Variant,
    small_config,
    smoke_config,
)
from compgen.runners.llm_icl_coverage.run import run_experiment

_STRUCTURE_BY_NAME = {structure.value: structure for structure in ICLTaskStructure}
_STRUCTURE_ORDER = {structure: index for index, structure in enumerate(ICLTaskStructure)}
_FORMAT_BY_NAME = {fmt.value: fmt for fmt in ICLAnswerFormat}
_FORMAT_ORDER = {fmt: index for index, fmt in enumerate(ICLAnswerFormat)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the coverage-controlled in-context compositional "
        "generalization evaluation for OpenAI-compatible chat models."
    )
    parser.add_argument("--preset", choices=("smoke", "small"), default=None)
    for name, typ in (
        ("base-url", str),
        ("model", str),
        ("api-key-env", str),
        ("max-tokens", int),
        ("timeout", float),
        ("max-retries", int),
        ("backoff-base", float),
        ("max-backoff", float),
        ("max-concurrency", int),
        ("cache-dir", str),
        ("max-requests", int),
        ("token-set-size", int),
        ("seen-ratio", float),
        ("demo-pool-size", int),
        ("id-test-size", int),
        ("ood-test-size", int),
        ("token-alphabet", str),
        ("dataset-seed", int),
        ("k-max", int),
        ("repeats", int),
        ("seed", int),
        ("output-dir", str),
        ("tracking-uri", str),
    ):
        parser.add_argument(f"--{name}", type=typ, default=None)
    parser.add_argument(
        "--structures",
        nargs="+",
        default=None,
        help="Task structures: two_hop parallel_two_hop three_hop non_tree",
    )
    parser.add_argument(
        "--demo-counts",
        nargs="+",
        type=int,
        default=None,
        help="In-context demonstration counts",
    )
    parser.add_argument(
        "--answer-formats",
        nargs="+",
        default=None,
        help="Answer formats: direct cot",
    )
    parser.add_argument(
        "--mock-endpoint",
        action="store_true",
        default=False,
        help="Serve an in-process mock OpenAI-compatible endpoint on localhost "
        "(offline smoke path; no API key required)",
    )
    parser.add_argument(
        "--mock-delay",
        type=float,
        default=0.0,
        help="Artificial delay (seconds) per mock endpoint response",
    )
    parser.add_argument(
        "--coverage-evidence",
        action="store_true",
        default=False,
        help="Write coverage_evidence.json with equivalence witnesses for "
        "distinct positive query k-cutoffs (default: off)",
    )
    parser.add_argument("--no-track", action="store_true", default=False)
    return parser


def _flatten(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if values is None:
        return None
    flat: List[str] = []
    for value in values:
        flat.extend(part for part in str(value).split(",") if part)
    return flat


def _parse_variants(args: argparse.Namespace, base: ExperimentConfig) -> Optional[tuple]:
    if not (args.structures or args.demo_counts or args.answer_formats):
        return None
    if args.structures:
        names = [name.strip() for name in _flatten(args.structures)]
        unknown = [name for name in names if name not in _STRUCTURE_BY_NAME]
        if unknown:
            raise ValueError(
                f"unknown task structure(s) {unknown}; choose from "
                f"{sorted(_STRUCTURE_BY_NAME)}"
            )
        structures = [_STRUCTURE_BY_NAME[name] for name in names]
    else:
        structures = sorted(
            {variant.structure for variant in base.variants},
            key=lambda item: _STRUCTURE_ORDER[item],
        )
    if args.demo_counts:
        counts = list(args.demo_counts)
    else:
        counts = sorted({variant.demonstration_count for variant in base.variants})
    if args.answer_formats:
        names = [name.strip() for name in _flatten(args.answer_formats)]
        unknown = [name for name in names if name not in _FORMAT_BY_NAME]
        if unknown:
            raise ValueError(
                f"unknown answer format(s) {unknown}; choose from "
                f"{sorted(_FORMAT_BY_NAME)}"
            )
        formats = [_FORMAT_BY_NAME[name] for name in names]
    else:
        formats = sorted(
            {variant.answer_format for variant in base.variants},
            key=lambda item: _FORMAT_ORDER[item],
        )
    return tuple(
        Variant(structure=structure, demonstration_count=count, answer_format=fmt)
        for structure in structures
        for count in counts
        for fmt in formats
    )


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    if args.preset == "smoke":
        base = smoke_config()
    elif args.preset == "small":
        base = small_config()
    else:
        base = ExperimentConfig()

    updates: Dict[str, Any] = {}
    simple = {
        "token_set_size": args.token_set_size,
        "seen_ratio": args.seen_ratio,
        "demo_pool_size": args.demo_pool_size,
        "id_test_size": args.id_test_size,
        "ood_test_size": args.ood_test_size,
        "token_alphabet": args.token_alphabet,
        "dataset_seed": args.dataset_seed,
        "k_max": args.k_max,
        "repeats": args.repeats,
        "seed": args.seed,
        "max_requests": args.max_requests,
        "output_dir": args.output_dir,
        "tracking_uri": args.tracking_uri,
    }
    for key, value in simple.items():
        if value is not None:
            updates[key] = value
    if args.no_track:
        updates["track"] = False
    if args.coverage_evidence:
        updates["coverage_evidence"] = True

    client_updates: Dict[str, Any] = {}
    client_fields = {
        "base_url": args.base_url,
        "model": args.model,
        "api_key_env": args.api_key_env,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "max_retries": args.max_retries,
        "backoff_base": args.backoff_base,
        "max_backoff": args.max_backoff,
        "max_concurrency": args.max_concurrency,
        "cache_dir": args.cache_dir,
    }
    for key, value in client_fields.items():
        if value is not None:
            client_updates[key] = value
    if client_updates:
        updates["client"] = replace(base.client, **client_updates)

    variants = _parse_variants(args, base)
    if variants is not None:
        updates["variants"] = variants
    return replace(base, **updates)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)

    summary: Dict[str, Any]
    if args.mock_endpoint:
        from compgen.runners.llm_icl_coverage.mock_endpoint import MockEndpoint

        with MockEndpoint(delay=args.mock_delay) as endpoint:
            config = replace(
                config,
                client=replace(config.client, base_url=endpoint.base_url),
            )
            summary = run_experiment(config, require_api_key=False)
            print(
                f"Mock endpoint base_url={endpoint.base_url} "
                f"requests={endpoint.request_count}"
            )
    else:
        try:
            summary = run_experiment(config)
        except CredentialError as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2)

    print(f"Run {summary['run_id']} -> {summary['output_dir']}")
    for entry in summary["variants"]:
        result = entry["summary"]
        print(
            f"{entry['variant']}: accuracy={result['accuracy']:.3f} "
            f"({result['correct']}/{result['total']}) "
            f"unparseable={result['unparseable']} "
            f"errors={result['request_errors']}"
        )
    total = summary["total"]
    print(
        f"total: accuracy={total['accuracy']:.3f} "
        f"({total['correct']}/{total['total']}) "
        f"network_requests={summary['network_requests']}"
    )
    return summary


if __name__ == "__main__":
    main()
