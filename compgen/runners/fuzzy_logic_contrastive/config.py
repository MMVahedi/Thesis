"""Configuration for the fuzzy-logic four-model contrastive experiment.

Holds the single study configuration and derives the four model variants:
softmax and linear attention, each with a zero and a positive contrastive
coefficient. Defaults follow the reference "Attention as a Hypernetwork"
fuzzy-logic setup: ``logic_4var_2term``, 50,000 optimizer steps at batch size
128 (~6.4M training examples), 8 attention heads with total Q/K and V widths of
16 (2 per head), and a 256-wide feed-forward block.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from compgen.datasets.torch_datasets.fuzzy_logic_online import TASKS

# Attention labels the runner can build. This is an experiment-local list of the
# architectures this study compares (see run.py, which maps each label to its
# concrete attention class and constructs the object); it is not a model-layer
# registry. `triangular` is pair-level and not sequence-composable, so it is
# excluded.
SUPPORTED_ATTENTION_TYPES = ("softmax", "linear", "multiterm")

# Gating modes for the multi-term attention architecture (lower-case labels for
# the experiment configuration; mapped to the typed TermGating enum in run.py).
TERM_GATING_MODES = ("fixed", "global", "head")

# Contrastive representations derived from the final layer's attention. "matrix"
# flattens the full `(B, H, N, N)` attention, "row" keeps the response token's
# attention over key positions `(B, H*N)`, and "code" keeps the response token's
# attention to itself per head `(B, H)`. `code` is the default.
CONTRASTIVE_REPRESENTATIONS = ("matrix", "row", "code")

# Positive-pair selection modes for the contrastive loss: "any" shares a term
# at any position, "same_position" requires a shared term at the same column.
POSITIVE_MATCH_MODES = ("any", "same_position")


@dataclass(frozen=True)
class Variant:
    """One model in the comparison: an architecture and a contrastive weight."""

    attention_type: str
    lambda_contrastive: float

    @property
    def name(self) -> str:
        return f"{self.attention_type}_lambda{self.lambda_contrastive:g}"


@dataclass
class ExperimentConfig:
    """Configuration for the fuzzy-logic contrastive comparison."""

    # Reference task and training budget: 50,000 optimizer steps at batch size
    # 128. Training batches are streamed on the fly, so no fixed training-set
    # sample count is materialized.
    task: str = "logic_4var_2term"
    max_steps: int = 50_000
    num_eval: int = 16_000
    batch_size: int = 128
    seq_len: int = 16
    # Reference function splits: half of in-distribution functions held out for
    # test, 25% of conjunctions held out for OOD.
    frac_test: float = 0.5
    frac_ood_conj: float = 0.25

    # Contrastive objective.
    lambda_contrastive: float = 0.05
    temperature: float = 1.0
    # Which reduction of the final layer's attention forms the contrastive
    # representation: "matrix" (full `(B, H*N*N)`), "row" (response-token row,
    # `(B, H*N)`), or "code" (response-token self-attention per head, `(B, H)`).
    contrastive_representation: str = "code"
    # How term identity defines positive pairs in the contrastive loss:
    # "any" (default) counts pairs sharing at least one term at any position;
    # "same_position" counts only pairs sharing at least one term at the same
    # column index of the term-identifier sequence.
    positive_match: str = "any"
    seed: int = 2024
    attention_types: Tuple[str, ...] = ("softmax", "linear")

    # Model architecture (reference fuzzy-logic transformer widths).
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 8
    # Per-head query/key dimension. Reference total Q/K width is 16 across 8
    # heads -> 2 per head. `None` falls back to hidden_dim // num_heads.
    qk_head_dim: Optional[int] = 2
    # Per-head value dimension. Reference total V width is 16 -> 2 per head.
    v_head_dim: Optional[int] = 2
    # Feed-forward hidden width (reference mlp_dim=256). `None` -> hidden_dim.
    ffn_dim: Optional[int] = 256
    # Dropout on the residual and feed-forward path.
    dropout_rate: float = 0.0
    # Pre-norm LayerNorm on both attention and feed-forward sublayers.
    use_norm: bool = True
    # Multi-term attention architecture options (used when "multiterm" is
    # selected in attention_types). With reference qk_head_dim=2 the only
    # non-equivalent split is num_terms=2 (term_dim=1).
    multiterm_num_terms: int = 2
    multiterm_term_temperature: float = 1.0
    multiterm_gate_mode: str = "global"

    # Optimization. By default use the reference per-step linear warmup (100
    # steps) then cosine decay to 0.1 * learning_rate; selective weight decay
    # decays 2-D weights only and exempts biases/LayerNorm parameters.
    learning_rate: float = 1e-3
    # Floor for the cosine schedule; None resolves to 0.1 * learning_rate,
    # matching the reference cosine decay to 0.1x base lr.
    min_learning_rate: Optional[float] = None
    use_scheduler: bool = True
    weight_decay: float = 0.1
    warmup_steps: int = 100

    # Periodic evaluation / history cadence for step-based training.
    eval_every_steps: int = 1_000
    record_every_steps: int = 1_000

    # Runtime.
    device: str = "auto"
    track: bool = True
    # Quiet mode: skip the training progress bar and summary lines.
    quiet: bool = False
    # Maximum number of model variants trained simultaneously. 1 (the default)
    # trains variants sequentially; values above 1 spawn one worker process per
    # variant up to the limit. Results are identical either way for a fixed
    # seed.
    max_parallel_variants: int = 1
    # Persist the training history next to each variant's metrics as
    # ``<run_name>.history.jsonl`` (one JSON object per recorded step). Disable
    # for metrics-only runs.
    save_history: bool = True
    # Save a per-variant training-curve figure (train/test MSE and R² per
    # recorded step) as ``<run_name>.png`` next to the metrics.
    plot: bool = True
    # Post-training PCA/t-SNE view of the final layer's response-token
    # attention (see pca.py, aligned with the "Attention as a Hypernetwork"
    # latent-code analysis): number of held-out samples embedded; 0 disables
    # both figures.
    pca_samples: int = 256
    output_dir: str = "results/fuzzy_logic_contrastive"

    def __post_init__(self) -> None:
        # Resolve architecture widths left as `None` from the other
        # hyperparameters: both attention head dimensions default to an even
        # split of hidden_dim across heads, and the feed-forward width defaults
        # to hidden_dim.
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.qk_head_dim is None:
            self.qk_head_dim = self.hidden_dim // self.num_heads
        if self.v_head_dim is None:
            self.v_head_dim = self.hidden_dim // self.num_heads
        if self.ffn_dim is None:
            self.ffn_dim = self.hidden_dim
        if self.multiterm_num_terms < 1:
            raise ValueError("multiterm_num_terms must be at least 1")
        if self.multiterm_term_temperature <= 0:
            raise ValueError("multiterm_term_temperature must be positive")
        if self.multiterm_gate_mode not in TERM_GATING_MODES:
            raise ValueError(
                f"Unknown multiterm_gate_mode {self.multiterm_gate_mode!r}; "
                f"choose from {list(TERM_GATING_MODES)}"
            )
        if "multiterm" in self.attention_types:
            if self.qk_head_dim % self.multiterm_num_terms != 0:
                raise ValueError(
                    "qk_head_dim must be divisible by multiterm_num_terms "
                    f"({self.qk_head_dim} % {self.multiterm_num_terms} != 0)"
                )

        if self.task not in TASKS:
            raise ValueError(f"Unknown task {self.task!r}; choose from {sorted(TASKS)}")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.contrastive_representation not in CONTRASTIVE_REPRESENTATIONS:
            raise ValueError(
                f"Unknown contrastive_representation {self.contrastive_representation!r}; "
                f"choose from {list(CONTRASTIVE_REPRESENTATIONS)}"
            )
        if self.positive_match not in POSITIVE_MATCH_MODES:
            raise ValueError(
                f"Unknown positive_match {self.positive_match!r}; "
                f"choose from {list(POSITIVE_MATCH_MODES)}"
            )
        if self.lambda_contrastive <= 0:
            raise ValueError(
                "lambda_contrastive must be positive so the four variants are distinct"
            )
        if self.max_steps <= 0 or self.num_eval <= 0:
            raise ValueError("max_steps and num_eval must be positive")
        if self.eval_every_steps < 1 or self.record_every_steps < 1:
            raise ValueError("eval_every_steps and record_every_steps must be positive")
        if self.min_learning_rate is None:
            self.min_learning_rate = 0.1 * self.learning_rate
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if not 0.0 < self.frac_test < 1.0:
            raise ValueError("frac_test must be strictly between 0 and 1")
        if not 0.0 < self.frac_ood_conj < 1.0:
            raise ValueError("frac_ood_conj must be strictly between 0 and 1")
        if self.max_parallel_variants < 1:
            raise ValueError("max_parallel_variants must be at least 1")
        if self.pca_samples < 0:
            raise ValueError("pca_samples must be non-negative (0 disables)")
        if self.batch_size < 2:
            raise ValueError("contrastive training requires batch_size >= 2")
        if self.num_eval // self.batch_size < 1:
            raise ValueError("batch_size is larger than the evaluation set")
        if not self.attention_types:
            raise ValueError("at least one attention type is required")
        for name in self.attention_types:
            if name not in SUPPORTED_ATTENTION_TYPES:
                raise ValueError(
                    f"Unsupported attention type {name!r}; "
                    f"choose from {list(SUPPORTED_ATTENTION_TYPES)}"
                )

    @property
    def task_spec(self) -> dict:
        return TASKS[self.task]

    @property
    def num_variables(self) -> int:
        return self.task_spec["num_variables"]

    @property
    def num_terms(self) -> int:
        return self.task_spec["num_terms"]

    @property
    def input_dim(self) -> int:
        return self.num_variables + 1

    def variants(self) -> List[Variant]:
        """The four model variants: each architecture at zero and positive λ."""
        variants: List[Variant] = []
        for attention_type in self.attention_types:
            variants.append(Variant(attention_type, 0.0))
            variants.append(Variant(attention_type, self.lambda_contrastive))
        return variants