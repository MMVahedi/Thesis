# Proposal

## Why

The literature review on trainable Q/K decompositions identifies budget-neutral multi-term Q/K attention as the cleanest first experiment: it splits each head's rank-`r` scorer into `M` terms of rank `k` with `Mk = r`, so total Q/K parameter count and (when fused) QK compute match standard attention, while layer/head coefficient gating supplies the inductive bias that distinguishes the method from a mere reparameterization. The model layer currently provides softmax, linear, Strassen, third-order, and triangular attention, but no trainable multi-term Q/K variant to run this ablation.

## What Changes

- Add `MultiTermAttention`, a sequence-composable attention architecture implementing the paper's pre-softmax multi-term Q/K split: `M` terms of rank `k = r / M`, positive gate weights produced by softmax with a configurable temperature and variance-preserving normalization, and a fused Q/K path that preserves standard attention's `2·H·d·r` Q/K parameter budget. With `M = 1` (or fixed equal weights at `Mk = r`) it reduces to ordinary softmax attention.
- Provide the paper's initial gating ablation options through a typed `TermGating` enum: fixed equal coefficients (reparameterization control), learned global (per-module, shared across heads) coefficients, and learned per-head coefficients.
- Support the existing attention contract: independent Q/K and V head dimensions, optional additive `score_bias` (including causal decoding), `(attention_output, attention_weights)` return with `(batch, heads, length, length)` weights, no mask argument, no dropout, no bias, and hidden-state-only inputs.
- Register the architecture as `AttentionArchitecture.MULTITERM` with config fields (`num_terms`, `term_temperature`, `gate_mode`) on `ModelConfig`, factory construction, package exports, and direct class import.
- Document the new architecture in the attention package docstring, `AGENTS.md`, and `README.md` where the attention architecture inventory is described.

Non-goals for this change: post-softmax term mixture, differential/signed attention, residual structured branches, shared interaction bases, token-conditioned routing, regularizer losses, and layer-specific parameter tables inside a shared module instance (per-layer specialization is available when a caller constructs separate attention modules per layer, as the composition factory already does).

## Capabilities

### New Capabilities
- None.

### Modified Capabilities
- `model-layer`: add requirements and scenarios for a budget-neutral multi-term attention architecture, its typed gating/configuration/factory selection, and an explicit allowance for its zero-constructed gate logits under the model-level initialization contract.

## Impact

- New file `compgen/models/attentions/multiterm.py`; export through `compgen/models/attentions/__init__.py`.
- Changes to `compgen/models/configs.py` (`AttentionArchitecture`, new `TermGating`, `ModelConfig` fields), `compgen/models/factory.py` (factory branch/extra construction arguments), and `compgen/models/__init__.py` (public exports).
- Existing task models, encoder layers, runners, and analytics consume attention through the shared interface and need no contract changes; they automatically accept the new enum member through the factory.
- Documentation updates in `AGENTS.md` and `README.md`.
- No new dependencies or runtime requirements; uses existing PyTorch and `opt_einsum` conventions.
