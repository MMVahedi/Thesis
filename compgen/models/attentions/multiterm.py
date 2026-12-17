"""
Budget-neutral multi-term query/key attention mixer.

Splits each head's query/key rank ``r`` into ``M`` equal terms of dimension
``k = r / M`` (so ``M * k = r``), weights the terms with positive,
variance-preserving coefficients, and combines them into one softmax score
matrix. Because the term axis is folded back into the query/key width before
the score contraction, the forward pass uses a single QK GEMM and keeps the
standard attention Q/K parameter budget ``2 * H * d * r``.

Gating modes are selected by the typed ``TermGating`` enum:

- ``FIXED``: equal coefficients across terms (no learnable gate parameters).
- ``GLOBAL``: one learned logit per term, shared across heads.
- ``HEAD``: one learned logit per head and term.

For learned modes, coefficients are ``softmax(gate_logits / temperature)`` and
are normalized to unit Euclidean norm. Gate logits are constructed as zeros so
all modes start with equal coefficients. Configuration and shared mechanics
live in ``BaseAttention``.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
from opt_einsum import contract

from compgen.models.attentions.base import BaseAttention
from compgen.models.configs import TermGating


class MultiTermAttention(BaseAttention):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 1,
        qk_head_dim: Optional[int] = None,
        v_head_dim: Optional[int] = None,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        num_terms: int = 4,
        term_temperature: float = 1.0,
        gate_mode: TermGating = TermGating.FIXED,
    ):
        if not isinstance(gate_mode, TermGating):
            raise TypeError(
                "gate_mode must be a TermGating enum member, not "
                f"{type(gate_mode).__name__}"
            )
        if (
            not isinstance(num_terms, int)
            or isinstance(num_terms, bool)
            or num_terms < 1
        ):
            raise ValueError("num_terms must be a positive integer.")
        if not math.isfinite(term_temperature) or term_temperature <= 0:
            raise ValueError("term_temperature must be finite and positive.")

        super().__init__(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            qk_head_dim=qk_head_dim,
            v_head_dim=v_head_dim,
            dtype=dtype,
            device=device,
        )

        if self.qk_head_dim % num_terms != 0:
            raise ValueError(
                "qk_head_dim must be divisible by num_terms; got "
                f"qk_head_dim={self.qk_head_dim} and num_terms={num_terms}"
            )

        self.num_terms = num_terms
        self.term_temperature = float(term_temperature)
        self.gate_mode = gate_mode
        self.term_dim = self.qk_head_dim // num_terms
        # The variance-preserving coefficients make the combined score
        # variance proportional to the term dimension, so scale by sqrt(k)
        # rather than the base sqrt(r).
        self.scaler = 1 / math.sqrt(self.term_dim)

        # Projections are bias-free, matching the sibling architectures.
        self.query = nn.Linear(
            hidden_dim, self.qk_dim, bias=False, dtype=dtype, device=device
        )
        self.key = nn.Linear(
            hidden_dim, self.qk_dim, bias=False, dtype=dtype, device=device
        )
        self.value = nn.Linear(
            hidden_dim, self.v_dim, bias=False, dtype=dtype, device=device
        )

        # Zero-constructed structural gate logits give uniform coefficients at
        # initialization; fixed gating has no learnable gate parameters.
        if gate_mode is TermGating.GLOBAL:
            self.gate_logits = nn.Parameter(
                torch.zeros(self.num_terms, dtype=dtype, device=device)
            )
        elif gate_mode is TermGating.HEAD:
            self.gate_logits = nn.Parameter(
                torch.zeros(self.num_heads, self.num_terms, dtype=dtype, device=device)
            )
        else:
            self.gate_logits = None

    def _term_coefficients(self, reference: torch.Tensor) -> torch.Tensor:
        """Return variance-preserving positive coefficients shaped ``(H, M)``."""
        if self.gate_mode is TermGating.FIXED:
            return torch.full(
                (self.num_heads, self.num_terms),
                1.0 / math.sqrt(self.num_terms),
                dtype=reference.dtype,
                device=reference.device,
            )

        if self.gate_mode is TermGating.GLOBAL:
            logits = self.gate_logits.unsqueeze(0).expand(
                self.num_heads, self.num_terms
            )
        else:
            logits = self.gate_logits

        weights = torch.softmax(logits / self.term_temperature, dim=-1)
        norm = torch.sqrt(
            weights.square().sum(dim=-1, keepdim=True)
        ).clamp_min(1e-12)
        return weights / norm

    def forward(self, hidden_state, score_bias=None):
        batch, length, _ = hidden_state.shape

        q = self._split_heads(self.query(hidden_state), self.qk_head_dim)
        k = self._split_heads(self.key(hidden_state), self.qk_head_dim)
        v = self._split_heads(self.value(hidden_state), self.v_head_dim)

        # Split each head's query/key width r into M contiguous terms of width k.
        q = q.reshape(
            batch, self.num_heads, length, self.num_terms, self.term_dim
        )
        k = k.reshape(
            batch, self.num_heads, length, self.num_terms, self.term_dim
        )

        # Fold positive sqrt(alpha) into Q and K so the combined score is a
        # single contraction over width r with one GEMM.
        alpha = self._term_coefficients(hidden_state)
        scale = torch.sqrt(alpha)[None, :, None, :, None]
        q = (q * scale).flatten(-2)
        k = (k * scale).flatten(-2)

        scores = contract("bhid,bhjd->bhij", q, k) * self.scaler
        if score_bias is not None:
            scores = scores + score_bias

        att_weights = scores.softmax(dim=-1)

        att = contract("bhij,bhjd->bhid", att_weights, v)
        att = self._merge_heads(att)
        att = self._apply_out_proj(att)

        return att, att_weights
