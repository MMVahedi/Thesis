"""Configuration dataclasses and presets for the LLM ICL coverage experiment.

The experiment evaluates a frozen LLM (via an OpenAI-compatible chat endpoint)
on the coverage-principle compositional tasks.  A variant varies the task
structure, the number of in-context demonstrations, and the answer format; the
run-level configuration holds task-generation sizes, coverage evidence cap
(``k_max``), client settings, request budget, and output/tracking options.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from compgen.datasets.generators.icl_composition import (
    ICLTaskConfig,
    ICLTaskStructure,
)


class ICLAnswerFormat(Enum):
    """How demonstrations present the answer in the prompt."""

    DIRECT = "direct"
    COT = "cot"


@dataclass(frozen=True)
class ModelClientConfig:
    """Configuration for the OpenAI-compatible chat-completions client."""

    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key_env: str = "OPENAI_API_KEY"
    max_tokens: int = 16
    timeout: float = 60.0
    max_retries: int = 5
    backoff_base: float = 1.0
    max_backoff: float = 30.0
    max_concurrency: int = 4
    cache_dir: str = "data/llm_icl_coverage_cache"

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.api_key_env, str) or not self.api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty string")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if self.backoff_base < 0 or self.max_backoff < 0:
            raise ValueError("backoff_base and max_backoff must be non-negative")
        if isinstance(self.max_concurrency, bool) or not isinstance(self.max_concurrency, int) or self.max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if not isinstance(self.cache_dir, str) or not self.cache_dir.strip():
            raise ValueError("cache_dir must be a non-empty string")


@dataclass(frozen=True)
class Variant:
    """One evaluated combination of structure, demonstration count, and format."""

    structure: ICLTaskStructure = ICLTaskStructure.TWO_HOP
    demonstration_count: int = 8
    answer_format: ICLAnswerFormat = ICLAnswerFormat.DIRECT

    def __post_init__(self) -> None:
        if not isinstance(self.structure, ICLTaskStructure):
            raise TypeError(
                "structure must be an ICLTaskStructure enum member, not "
                f"{type(self.structure).__name__}"
            )
        if not isinstance(self.answer_format, ICLAnswerFormat):
            raise TypeError(
                "answer_format must be an ICLAnswerFormat enum member, not "
                f"{type(self.answer_format).__name__}"
            )
        if (
            isinstance(self.demonstration_count, bool)
            or not isinstance(self.demonstration_count, int)
            or self.demonstration_count < 0
        ):
            raise ValueError("demonstration_count must be a non-negative integer")

    @property
    def name(self) -> str:
        return (
            f"{self.structure.value}_n{self.demonstration_count}_"
            f"{self.answer_format.value}"
        )


@dataclass
class ExperimentConfig:
    """Configuration for one coverage-stratified in-context evaluation run."""

    # Task generation.
    token_set_size: int = 8
    seen_ratio: float = 0.7
    demo_pool_size: int = 128
    id_test_size: int = 32
    ood_test_size: int = 32
    token_alphabet: Optional[str] = None
    dataset_seed: int = 42

    # Coverage evidence cap and evaluation sampling.
    k_max: int = 8
    repeats: int = 1
    seed: int = 42

    # Variants to evaluate (structure × demonstration count × answer format).
    variants: Tuple[Variant, ...] = (Variant(),)

    # Model endpoint and request budget.
    client: ModelClientConfig = field(default_factory=ModelClientConfig)
    max_requests: int = 500

    # Runtime / artifacts / tracking.
    coverage_evidence: bool = False
    track: bool = True
    tracking_uri: Optional[str] = None
    output_dir: str = "results/llm_icl_coverage"

    def __post_init__(self) -> None:
        if (
            isinstance(self.token_set_size, bool)
            or not isinstance(self.token_set_size, int)
            or self.token_set_size < 2
        ):
            raise ValueError("token_set_size must be an integer >= 2")
        if not (0.0 < float(self.seen_ratio) < 1.0):
            raise ValueError("seen_ratio must be in (0, 1)")
        for name in ("demo_pool_size", "id_test_size", "ood_test_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            isinstance(self.k_max, bool)
            or not isinstance(self.k_max, int)
            or self.k_max < 1
        ):
            raise ValueError("k_max must be an integer >= 1")
        if (
            isinstance(self.repeats, bool)
            or not isinstance(self.repeats, int)
            or self.repeats < 1
        ):
            raise ValueError("repeats must be an integer >= 1")
        if not isinstance(self.client, ModelClientConfig):
            raise TypeError("client must be a ModelClientConfig")
        if not isinstance(self.coverage_evidence, bool):
            raise TypeError("coverage_evidence must be a bool")
        if (
            isinstance(self.max_requests, bool)
            or not isinstance(self.max_requests, int)
            or self.max_requests < 1
        ):
            raise ValueError("max_requests must be an integer >= 1")
        if not self.variants:
            raise ValueError("at least one variant is required")
        if not all(isinstance(variant, Variant) for variant in self.variants):
            raise TypeError("variants must contain Variant instances")
        names = [variant.name for variant in self.variants]
        if len(set(names)) != len(names):
            raise ValueError(f"variant names must be unique, got {names}")
        for variant in self.variants:
            if variant.demonstration_count > self.demo_pool_size:
                raise ValueError(
                    f"variant {variant.name} asks for "
                    f"{variant.demonstration_count} demonstrations but "
                    f"demo_pool_size={self.demo_pool_size}"
                )
        # Validate the task-generation parameters eagerly (token alphabet,
        # split sizes) without generating data.
        for structure in {variant.structure for variant in self.variants}:
            task_config_for(self, structure)

    @property
    def resolved_output_dir(self) -> str:
        return self.output_dir


def task_config_for(
    config: ExperimentConfig, structure: ICLTaskStructure
) -> ICLTaskConfig:
    """Build the generator config for one task structure of a run."""
    return ICLTaskConfig(
        structure=structure,
        token_set_size=config.token_set_size,
        seen_ratio=config.seen_ratio,
        demo_pool_size=config.demo_pool_size,
        id_test_size=config.id_test_size,
        ood_test_size=config.ood_test_size,
        token_alphabet=config.token_alphabet,
        seed=config.dataset_seed,
    )


def _convert(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (list, tuple)):
        return [_convert(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _convert(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return {item.name: _convert(getattr(value, item.name)) for item in fields(value)}
    return value


def resolve_config_dict(config: ExperimentConfig) -> Dict[str, Any]:
    """Return a JSON-serializable dict of every resolved configuration field."""
    record = _convert(config)
    record["variant_names"] = [variant.name for variant in config.variants]
    return record


def smoke_config(**overrides: Any) -> ExperimentConfig:
    """Return a tiny mock-friendly configuration for quick verification."""
    base = ExperimentConfig(
        token_set_size=5,
        seen_ratio=0.7,
        demo_pool_size=24,
        id_test_size=8,
        ood_test_size=8,
        dataset_seed=42,
        k_max=5,
        repeats=1,
        seed=7,
        variants=tuple(
            Variant(structure=structure, demonstration_count=count, answer_format=fmt)
            for structure in (ICLTaskStructure.TWO_HOP, ICLTaskStructure.NON_TREE)
            for count in (4, 12)
            for fmt in (ICLAnswerFormat.DIRECT, ICLAnswerFormat.COT)
        ),
        max_requests=500,
        track=False,
        output_dir="results/llm_icl_coverage_smoke",
    )
    return replace(base, **overrides) if overrides else base


def small_config(**overrides: Any) -> ExperimentConfig:
    """Return a small real-API evaluation configuration."""
    base = ExperimentConfig(
        token_set_size=10,
        seen_ratio=0.7,
        demo_pool_size=256,
        id_test_size=32,
        ood_test_size=32,
        dataset_seed=42,
        k_max=8,
        repeats=1,
        seed=42,
        variants=tuple(
            Variant(structure=structure, demonstration_count=count, answer_format=fmt)
            for structure in (ICLTaskStructure.TWO_HOP, ICLTaskStructure.NON_TREE)
            for count in (8, 24)
            for fmt in (ICLAnswerFormat.DIRECT, ICLAnswerFormat.COT)
        ),
        max_requests=2000,
        track=True,
        output_dir="results/llm_icl_coverage",
    )
    return replace(base, **overrides) if overrides else base
