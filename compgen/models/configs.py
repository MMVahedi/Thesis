"""
Model configuration for the model-layer factory.

This module defines the typed selection enums and the per-task configuration
dataclasses that ``compgen.models.factory.build_model`` consumes. Selection is
by enum member only — a raw string is never used to pick an attention
architecture or a feed-forward variant — so a config is declarative and
type-checked, while the concrete classes stay in their own modules.

- :class:`AttentionArchitecture`: the sequence-composable attention
  architectures a model may use. ``triangular`` is intentionally absent: it is
  pair-level ``(B, N, N, C)`` and not sequence-composable through
  ``EncoderLayer``.
- :class:`FeedForwardVariant`: the two feed-forward blocks.
- :class:`TermGating`: coefficient sharing modes for the multi-term attention
  architecture.

Per-task configuration types (:class:`Match3Config`, :class:`FuzzyLogicConfig`,
:class:`CompositionConfig`) share the common knobs on :class:`ModelConfig` and
add their task-specific inputs. The config's type — not a task-type field — selects which task model the
factory builds. The initialization policy is carried as a concrete
:class:`~compgen.models.initialization.WeightInitializer` subclass (a class, not
a string or enum), matching the model layer's no-string-scheme rule.

Runtime ``dtype``/``device`` are deliberately not configuration knobs in this
change; the factory relies on the task models' existing defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Tuple, Type

from compgen.models.initialization import (
    GPT2Initializer,
    ReferenceInitializer,
    WeightInitializer,
    XavierInitializer,
)


class AttentionArchitecture(Enum):
    """Sequence-composable attention architectures a configured model may use."""

    SOFTMAX = auto()
    LINEAR = auto()
    MULTITERM = auto()
    STRASSEN = auto()
    THIRD_ORDER = auto()


class FeedForwardVariant(Enum):
    """Feed-forward blocks a configured model may use."""

    RELU_STACK = auto()
    GELU = auto()


class TermGating(Enum):
    """Coefficient sharing modes for multi-term attention."""

    FIXED = auto()
    GLOBAL = auto()
    HEAD = auto()


@dataclass
class ModelConfig:
    """Common model knobs shared by every task configuration.

    The field types are the variation surface: attention architecture and head
    dimensions, feed-forward variant with width/depth, stack size and shape,
    regularization/normalization, and the initialization policy class. Subclasses
    add the task-specific inputs and override defaults where the task differs.
    """

    hidden_dim: int = 128
    num_layers: int = 1
    num_heads: int = 1
    qk_head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None
    attention: AttentionArchitecture = AttentionArchitecture.SOFTMAX
    ffn: FeedForwardVariant = FeedForwardVariant.RELU_STACK
    ffn_dim: Optional[int] = None
    ffn_depth: int = 3
    dropout_rate: float = 0.0
    use_norm: bool = False
    num_terms: int = 4
    term_temperature: float = 1.0
    gate_mode: TermGating = TermGating.FIXED
    initializer: Type[WeightInitializer] = XavierInitializer

    def __post_init__(self) -> None:
        # Selection is enum-only: reject raw strings (and anything else) up front
        # so a typo cannot silently drive architecture selection.
        if not isinstance(self.attention, AttentionArchitecture):
            raise TypeError(
                "attention must be an AttentionArchitecture enum member, not "
                f"{type(self.attention).__name__}"
            )
        if not isinstance(self.ffn, FeedForwardVariant):
            raise TypeError(
                "ffn must be a FeedForwardVariant enum member, not "
                f"{type(self.ffn).__name__}"
            )
        if not isinstance(self.gate_mode, TermGating):
            raise TypeError(
                "gate_mode must be a TermGating enum member, not "
                f"{type(self.gate_mode).__name__}"
            )


@dataclass
class Match3Config(ModelConfig):
    """Configuration for the Match3 classifier task model."""

    # Match3's hand-crafted embedding divides its features by this scalar squared.
    embedding_norm_scalar: float = 1.0
    # Share one whole encoder layer across the stack (attention and feed-forward
    # are shared regardless; this additionally shares the normalization layer).
    share_layers: bool = False


@dataclass
class FuzzyLogicConfig(ModelConfig):
    """Configuration for the fuzzy-logic regression task model.

    ``input_dim`` is the fuzzy-logic input width (``num_variables + 1``); the 4
    default matches the reference 3-variable task. ``ffn_dim=None`` means the
    feed-forward width follows ``hidden_dim``.
    """

    input_dim: int = 4
    num_layers: int = 2
    num_heads: int = 8
    use_norm: bool = True
    ffn: FeedForwardVariant = FeedForwardVariant.GELU
    initializer: Type[WeightInitializer] = ReferenceInitializer


@dataclass
class CompositionConfig(ModelConfig):
    """Configuration for the GrokkedTransformer composition causal decoder.

    Defaults follow the reference GPT-2-base skeleton and the paper's
    composition training setup where applicable (768 hidden width, 12 heads,
    3072 MLP width, block size 10, GPT-2-style fresh initialization).
    ``use_norm=False`` corresponds to the reference ``no_ln`` switch.
    """

    vocab_size: int = 2206
    block_size: int = 10
    reserved_base_vocab_size: int = 0
    vocab_padding_multiple: int = 8
    hidden_dim: int = 768
    num_layers: int = 4
    num_heads: int = 12
    ffn: FeedForwardVariant = FeedForwardVariant.GELU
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
    id_relation_ids: Tuple[int, ...] = ()
    ood_relation_ids: Tuple[int, ...] = ()
    initializer: Type[WeightInitializer] = GPT2Initializer

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.vocab_size <= 0 or self.block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        if self.reserved_base_vocab_size < 0 or self.vocab_padding_multiple < 1:
            raise ValueError(
                "reserved_base_vocab_size must be >= 0 and "
                "vocab_padding_multiple must be >= 1"
            )
        if self.re_embed and not self.add_recurrence:
            raise ValueError("re_embed requires add_recurrence")
        if self.share_mlp and self.add_memory:
            raise ValueError("share_mlp and add_memory are mutually exclusive")
        if self.add_memory and self.num_layers % 2 != 0:
            raise ValueError("add_memory requires an even number of layers")