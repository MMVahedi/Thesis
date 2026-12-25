"""Orchestration for the LLM in-context coverage experiment.

For each variant (task structure, demonstration count, answer format) and
repeat: generate or reuse the task data, sample the prompt's demonstration set
``D_ctx`` with a seeded RNG, compute every query's k-cutoff relative to exactly
``D_ctx`` through the coverage module, render the few-shot prompts, query the
configured OpenAI-compatible endpoint through the client (with caching), parse
the final answer token, and score exact match.

One invocation writes a fresh UUID-named run directory under the configured
gitignored output directory containing ``config.json``, ``items.jsonl``, and
``summary.json`` (accuracy and counts stratified by k-cutoff, split,
demonstration count, structure, and answer format), and logs the run through
``compgen.tracking`` when tracking is enabled.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import logging
import os
import random
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
logging.getLogger("mlflow").setLevel(logging.WARNING)

from compgen import tracking
from compgen.datasets.coverage import compute_coverage_evidence, compute_cutoffs
from compgen.datasets.generators.icl_composition import (
    ICLCompositionGenerator,
    ICLRecord,
    ICLTaskData,
    ICLTaskStructure,
)
from compgen.runners.llm_icl_coverage.client import OpenAICompatibleClient
from compgen.runners.llm_icl_coverage.config import (
    ExperimentConfig,
    Variant,
    resolve_config_dict,
    task_config_for,
)
from compgen.runners.llm_icl_coverage.prompts import parse_answer, render_prompt


def _sampling_seed(base_seed: int, variant_index: int, repeat: int) -> int:
    return (
        int(base_seed) * 1_000_003 + int(variant_index) * 1009 + int(repeat)
    ) & 0xFFFFFFFF


def _summarize(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(items)
    correct = sum(1 for item in items if item.get("correct"))
    unparseable = sum(1 for item in items if item.get("unparseable"))
    request_errors = sum(
        1 for item in items if item.get("request_error") is not None
    )
    return {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "unparseable": unparseable,
        "request_errors": request_errors,
    }


def _group(
    items: Sequence[Mapping[str, Any]], key_fields: Sequence[str]
) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[Tuple[str, ...], List[Mapping[str, Any]]] = {}
    for item in items:
        key = tuple(str(item[field]) for field in key_fields)
        grouped.setdefault(key, []).append(item)
    result: Dict[str, Dict[str, Any]] = {}
    for key in sorted(grouped):
        label = key[0] if len(key) == 1 else "|".join(key)
        result[label] = _summarize(grouped[key])
    return result


def _usage_totals(items: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    totals: Dict[str, int] = {}
    for item in items:
        usage = item.get("usage")
        if not isinstance(usage, dict):
            continue
        for key, value in usage.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            totals[str(key)] = totals.get(str(key), 0) + int(value)
    return totals


def _split_test_records(task: ICLTaskData) -> List[ICLRecord]:
    return list(task.id_test) + list(task.ood_test)


def _build_items(
    config: ExperimentConfig,
    variant: Variant,
    variant_index: int,
    task: ICLTaskData,
    client: OpenAICompatibleClient,
    run_id: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pool = list(task.demonstration_pool)
    test_records = _split_test_records(task)
    sequence_length = variant.structure.num_inputs
    items: List[Dict[str, Any]] = []
    evidence_records: List[Dict[str, Any]] = []
    for repeat in range(config.repeats):
        rng = random.Random(_sampling_seed(config.seed, variant_index, repeat))
        if variant.demonstration_count > len(pool):
            raise ValueError(
                f"variant {variant.name} asks for {variant.demonstration_count} "
                f"demonstrations but the demonstration pool has only {len(pool)}"
            )
        demonstrations = rng.sample(pool, variant.demonstration_count)
        observed = [(record.inputs, record.output) for record in demonstrations]
        cutoffs = compute_cutoffs(
            observed,
            [record.inputs for record in test_records],
            max_k=config.k_max,
            sequence_length=sequence_length,
        )
        if config.coverage_evidence:
            positive_k = sorted(
                {item.k_cutoff for item in cutoffs if item.k_cutoff > 0}
            )
            for k in positive_k:
                for record in compute_coverage_evidence(
                    observed, k, sequence_length=sequence_length
                ):
                    evidence_records.append(
                        {
                            "variant": variant.name,
                            "repeat": repeat,
                            "k": k,
                            **asdict(record),
                        }
                    )
        prompts = [
            render_prompt(demonstrations, record.inputs, variant.answer_format)
            for record in test_records
        ]
        results = client.complete_many(prompts)
        for query_index, (record, coverage, result) in enumerate(
            zip(test_records, cutoffs, results)
        ):
            if result.error is not None:
                parsed_answer: Optional[str] = None
                unparseable = False
                correct = False
            else:
                parsed = parse_answer(result.content, task.tokens)
                parsed_answer = parsed.answer
                unparseable = parsed.unparseable
                correct = parsed_answer == record.output
            items.append(
                {
                    "run_id": run_id,
                    "variant": variant.name,
                    "structure": variant.structure.value,
                    "answer_format": variant.answer_format.value,
                    "demonstration_count": variant.demonstration_count,
                    "repeat": repeat,
                    "split": record.split,
                    "query_index": query_index,
                    "query_inputs": list(record.inputs),
                    "expected_output": record.output,
                    "intermediates": list(record.intermediates),
                    "k_cutoff": coverage.k_cutoff,
                    "covered": coverage.covered,
                    "covered_at_k_max": coverage.covered_at_k_max,
                    "parsed_answer": parsed_answer,
                    "correct": bool(correct),
                    "unparseable": bool(unparseable),
                    "request_error": result.error,
                    "cached": bool(result.cached),
                    "attempts": int(result.attempts),
                    "usage": result.usage,
                    "response": result.content,
                }
            )
    return items, evidence_records


def _build_summary(
    config: ExperimentConfig,
    run_id: str,
    output_dir: Path,
    items: Sequence[Mapping[str, Any]],
    network_requests: int,
) -> Dict[str, Any]:
    total_summary = _summarize(items)
    variants_summary: List[Dict[str, Any]] = []
    for variant in config.variants:
        variant_items = [
            item for item in items if item["variant"] == variant.name
        ]
        variants_summary.append(
            {
                "variant": variant.name,
                "structure": variant.structure.value,
                "demonstration_count": variant.demonstration_count,
                "answer_format": variant.answer_format.value,
                "summary": _summarize(variant_items),
                "by_split": _group(variant_items, ["split"]),
                "by_k_cutoff": _group(variant_items, ["k_cutoff"]),
                "by_split_k_cutoff": _group(
                    variant_items, ["split", "k_cutoff"]
                ),
                "covered_at_k_max": sum(
                    1 for item in variant_items if item["covered_at_k_max"]
                ),
            }
        )
    return {
        "run_id": run_id,
        "output_dir": str(output_dir),
        "model": config.client.model,
        "base_url": config.client.base_url,
        "total": total_summary,
        "network_requests": network_requests,
        "cached_responses": sum(1 for item in items if item["cached"]),
        "covered_at_k_max": sum(
            1 for item in items if item["covered_at_k_max"]
        ),
        "usage_totals": _usage_totals(items),
        "by_k_cutoff": _group(items, ["k_cutoff"]),
        "by_split": _group(items, ["split"]),
        "by_demonstration_count": _group(items, ["demonstration_count"]),
        "by_structure": _group(items, ["structure"]),
        "by_answer_format": _group(items, ["answer_format"]),
        "by_split_k_cutoff": _group(items, ["split", "k_cutoff"]),
        "variants": variants_summary,
    }


def _log_to_tracking(
    config: ExperimentConfig, summary: Mapping[str, Any], output_dir: Path
) -> None:
    if config.tracking_uri is not None:
        tracking.configure(tracking_uri=config.tracking_uri)
    total = summary["total"]
    with tracking.start_run(run_name=f"llm_icl_coverage_{summary['run_id']}"):
        tracking.log_params(
            {
                "run_id": summary["run_id"],
                "model": config.client.model,
                "base_url": config.client.base_url,
                "token_set_size": config.token_set_size,
                "seen_ratio": config.seen_ratio,
                "demo_pool_size": config.demo_pool_size,
                "id_test_size": config.id_test_size,
                "ood_test_size": config.ood_test_size,
                "k_max": config.k_max,
                "repeats": config.repeats,
                "seed": config.seed,
                "dataset_seed": config.dataset_seed,
                "max_requests": config.max_requests,
                "variants": ";".join(variant.name for variant in config.variants),
            }
        )
        tracking.log_metrics(
            {
                "accuracy": float(total["accuracy"]),
                "total": float(total["total"]),
                "correct": float(total["correct"]),
                "unparseable": float(total["unparseable"]),
                "request_errors": float(total["request_errors"]),
                "network_requests": float(summary["network_requests"]),
                "cached_responses": float(summary["cached_responses"]),
            }
        )
        tracking.log_artifacts(output_dir)


def run_experiment(
    config: ExperimentConfig,
    *,
    client: Optional[OpenAICompatibleClient] = None,
    require_api_key: bool = True,
) -> Dict[str, Any]:
    """Run the coverage-stratified in-context evaluation and return the summary."""
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if client is None:
        client = OpenAICompatibleClient(
            config.client,
            max_requests=config.max_requests,
            require_api_key=require_api_key,
        )
    run_id = uuid.uuid4().hex
    output_dir = Path(config.output_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(resolve_config_dict(config), stream, indent=2, sort_keys=True)
    print(f"Run {run_id} -> {output_dir}", flush=True)

    task_cache: Dict[ICLTaskStructure, ICLTaskData] = {}
    items: List[Dict[str, Any]] = []
    evidence_records: List[Dict[str, Any]] = []
    for variant_index, variant in enumerate(config.variants):
        if variant.structure not in task_cache:
            task_cache[variant.structure] = ICLCompositionGenerator(
                task_config_for(config, variant.structure)
            ).generate()
        task = task_cache[variant.structure]
        variant_items, variant_evidence = _build_items(
            config, variant, variant_index, task, client, run_id
        )
        items.extend(variant_items)
        evidence_records.extend(variant_evidence)
        summary_so_far = _summarize(variant_items)
        print(
            f"Variant {variant.name}: accuracy={summary_so_far['accuracy']:.3f} "
            f"({summary_so_far['correct']}/{summary_so_far['total']}) "
            f"unparseable={summary_so_far['unparseable']} "
            f"errors={summary_so_far['request_errors']}",
            flush=True,
        )

    with (output_dir / "items.jsonl").open("w", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item) + "\n")

    if config.coverage_evidence:
        with (output_dir / "coverage_evidence.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(
                {"run_id": run_id, "records": evidence_records},
                stream,
                indent=2,
                sort_keys=True,
            )

    summary = _build_summary(config, run_id, output_dir, items, client.request_count)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    if config.track:
        _log_to_tracking(config, summary, output_dir)
    return summary
