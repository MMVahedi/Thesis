"""Configuration for the GrokkedTransformer composition experiment.

Defaults reproduce the reference main composition training setup where the
native package exposes the corresponding knobs (block size 10, batch 512,
learning rate 1e-4, warmup 2000, constant schedule, AdamW weight decay 0.01,
1.5M steps, fp16, fresh GPT-2-style initialization, added vocabulary tokens,
regular checkpoints every 50k steps and dense early checkpoints every 2k steps
through 40k).  Dataset size/ratio, layer count, widths, and cadence are all
configurable via the dataclass or CLI.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from compgen.models.configs import AttentionArchitecture

CONTRASTIVE_REPRESENTATIONS = ("matrix", "row", "code")
POSITIVE_MATCH_MODES = ("any", "same_position")
SCHEDULERS = ("constant_schedule_with_warmup", "constant")


@dataclass(frozen=True)
class Variant:
    """One model variant in the comparison."""

    attention: AttentionArchitecture = AttentionArchitecture.SOFTMAX
    lambda_contrastive: float = 0.0
    contrastive_representation: str = "code"
    temperature: float = 1.0
    positive_match: str = "any"

    def __post_init__(self) -> None:
        if not isinstance(self.attention, AttentionArchitecture):
            raise TypeError(
                "attention must be an AttentionArchitecture enum member, not "
                f"{type(self.attention).__name__}"
            )
        if self.lambda_contrastive < 0:
            raise ValueError("lambda_contrastive must be non-negative")
        if self.contrastive_representation not in CONTRASTIVE_REPRESENTATIONS:
            raise ValueError(
                f"Unknown contrastive_representation {self.contrastive_representation!r}; "
                f"choose from {list(CONTRASTIVE_REPRESENTATIONS)}"
            )
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.positive_match not in POSITIVE_MATCH_MODES:
            raise ValueError(
                f"Unknown positive_match {self.positive_match!r}; "
                f"choose from {list(POSITIVE_MATCH_MODES)}"
            )

    @property
    def name(self) -> str:
        return (
            f"{self.attention.name.lower()}_lambda{self.lambda_contrastive:g}_"
            f"{self.contrastive_representation}_{self.positive_match}"
        )


@dataclass
class ExperimentConfig:
    """Configuration for the GrokkedTransformer composition experiment."""

    # Dataset generation / reuse.
    data_dir: str = "data/grokked_composition"
    dataset_dir: Optional[str] = None
    generate_data: bool = True
    num_entities: int = 2000
    num_relations: int = 200
    out_degree: int = 20
    ood_atomic_ratio: float = 0.05
    test_size: int = 3000
    phi: float = 12.6
    num_hops: int = 2
    dataset_seed: int = 42
    reserved_base_vocab_size: int = 50257
    vocab_padding_multiple: int = 8

    # Model architecture.
    block_size: int = 10
    hidden_dim: int = 768
    num_layers: int = 4
    num_heads: int = 12
    qk_head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None
    ffn_dim: int = 3072
    dropout_rate: float = 0.1
    use_norm: bool = True
    no_mlp: bool = False
    share_mlp: bool = False
    add_recurrence: bool = False
    re_embed: bool = False
    re_embed_temp: float = 1.0
    add_memory: bool = False
    memory_dim: int = 1536
    relation_mean_shift: bool = False
    ood_relation_ids: Tuple[int, ...] = ()
    init_weights: bool = True
    add_tokens: bool = True

    # Optimization / paper-scale training.
    max_steps: int = 1_500_000
    batch_size: int = 512
    eval_batch_size: int = 512
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    scheduler: str = "constant_schedule_with_warmup"
    fp16: bool = True
    max_grad_norm: float = 1.0
    seed: int = 42

    # Evaluation / checkpoint cadence.
    save_step: int = 50_000
    save_step_dense: int = 40_000
    save_step_dense_interval: int = 2_000
    eval_every_steps: int = 50_000
    evaluate_during_training: bool = True
    predict_during_training: bool = True
    record_every_steps: int = 1000
    log_every_steps: int = 1000

    # Runtime.
    device: str = "auto"
    track: bool = True
    tracking_uri: Optional[str] = None
    output_dir: str = "results/grokked_composition"
    quiet: bool = False
    progress: bool = False
    save_history: bool = True

    # Comparison variants (the default is the softmax baseline).
    variants: Tuple[Variant, ...] = (Variant(),)

    def __post_init__(self) -> None:
        if self.dataset_dir is not None and self.generate_data:
            raise ValueError(
                "dataset_dir reuse requires generate_data=False"
            )
        if self.phi <= 0:
            raise ValueError("phi must be positive")
        if (
            isinstance(self.num_hops, bool)
            or not isinstance(self.num_hops, int)
            or self.num_hops < 2
        ):
            raise ValueError("num_hops must be an integer >= 2")
        if self.num_entities <= 0 or self.num_relations <= 0:
            raise ValueError("num_entities and num_relations must be positive")
        if not (0 < self.out_degree <= self.num_relations):
            raise ValueError("out_degree must be in (0, num_relations]")
        if self.test_size < 0:
            raise ValueError("test_size must be non-negative")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.block_size < self.num_hops + 3:
            raise ValueError(
                "block_size must be at least num_hops + 3 to hold a complete "
                f"composition example (got block_size={self.block_size}, "
                f"num_hops={self.num_hops})"
            )
        if self.hidden_dim <= 0 or self.num_layers <= 0 or self.num_heads <= 0:
            raise ValueError("hidden_dim, num_layers, and num_heads must be positive")
        if self.re_embed and not self.add_recurrence:
            raise ValueError("re_embed requires add_recurrence")
        if self.share_mlp and self.add_memory:
            raise ValueError("share_mlp and add_memory are mutually exclusive")
        if self.add_memory and self.num_layers % 2 != 0:
            raise ValueError("add_memory requires an even number of layers")
        if self.relation_mean_shift and not self.ood_relation_ids:
            raise ValueError(
                "relation_mean_shift requires non-empty ood_relation_ids"
            )
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch sizes must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.scheduler not in SCHEDULERS:
            raise ValueError(
                f"Unknown scheduler {self.scheduler!r}; choose from {list(SCHEDULERS)}"
            )
        for name in ("save_step", "save_step_dense", "save_step_dense_interval",
                     "eval_every_steps", "record_every_steps", "log_every_steps"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.record_every_steps < 1 or self.log_every_steps < 1:
            raise ValueError("record_every_steps and log_every_steps must be >= 1")
        if not self.variants:
            raise ValueError("at least one variant is required")
        if not all(isinstance(v, Variant) for v in self.variants):
            raise TypeError("variants must contain Variant instances")
        # Validate all variants eagerly.
        for variant in self.variants:
            _ = variant.name


def paper_config(**overrides: Any) -> ExperimentConfig:
    """Return the paper-scale default configuration with optional overrides."""
    return replace(ExperimentConfig(), **overrides)


def smoke_config(**overrides: Any) -> ExperimentConfig:
    """Return a tiny end-to-end configuration for quick verification."""
    base = ExperimentConfig(
        data_dir="data/grokked_composition_smoke",
        num_entities=40,
        num_relations=8,
        out_degree=4,
        test_size=32,
        phi=2.0,
        dataset_seed=42,
        reserved_base_vocab_size=0,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        ffn_dim=64,
        dropout_rate=0.0,
        max_steps=20,
        batch_size=16,
        eval_batch_size=16,
        learning_rate=1e-3,
        weight_decay=0.01,
        warmup_steps=2,
        fp16=False,
        save_step=10,
        save_step_dense=10,
        save_step_dense_interval=5,
        eval_every_steps=10,
        record_every_steps=1,
        log_every_steps=1,
        device="auto",
        track=False,
        output_dir="results/grokked_composition_smoke",
    )
    return replace(base, **overrides) if overrides else base


def resolve_config_dict(config: ExperimentConfig) -> Dict[str, Any]:
    """Return a JSON-serializable dict of every resolved configuration field."""
    def convert(value: Any) -> Any:
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if hasattr(value, "__dataclass_fields__"):
            return {field.name: convert(getattr(value, field.name)) for field in fields(value)}
        return value

    record = convert(config)
    record["variant_names"] = [variant.name for variant in config.variants]
    return record
