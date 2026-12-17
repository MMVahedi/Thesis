# Design

## Context

See `proposal.md` for motivation. The model layer currently builds every sequence-composable attention on `BaseAttention` (`compgen/models/attentions/base.py`), which owns head count, independent Q/K and V head dimensions, the score scaler, output-width reconciliation, and head split/merge helpers. Concrete architectures (`softmax.py`, `linear.py`, `strassen.py`, `third_order.py`) implement only the score computation and value aggregation. Attention modules are hidden-state-only transforms: `forward(hidden_state, score_bias=None)` returns `(output, attention_weights)` with weights shaped `(batch, heads, query, key)`; they accept no mask, dropout, or projection-bias knobs, may receive an additive `score_bias` (the composition decoder uses an upper-triangular `-inf` causal bias), and own no initialization policy — task models apply one initializer across the composed model.

Selection is typed: `AttentionArchitecture` lives in `compgen/models/configs.py`, and `compgen/models/factory.py` maps enum members to classes. `ModelConfig` is the shared base of `Match3Config`, `FuzzyLogicConfig`, and `CompositionConfig`; `build_attention(config)` constructs one attention module from config fields. Task model wiring differs: `Match3Model` and `FuzzyLogicModel` share one caller-supplied attention instance across every encoder layer, while `CompositionModel` receives one attention module per layer (the factory builds `num_layers` modules). The attention module is not given a layer index.

There is no dedicated test suite; verification is done with targeted Python checks against the existing classes and configs.

## Goals / Non-Goals

**Goals:**
- Implement the paper's pre-softmax budget-neutral multi-term Q/K split (`M` terms of dimension `k = r/M`) as a new `BaseAttention` subclass with a fused single-QK-GEMM forward path.
- Preserve the standard attention parameter budget (`2·H·d·r` Q/K projections) for any valid `M`, and preserve the existing attention contract (independent Q/K and V head dims, `score_bias`, `(output, weights)` return, no mask/dropout/bias, full hidden-state-only transform).
- Make fixed-equal gating an exact reparameterization control: with `Mk = r`, fixed equal coefficients, and identical projections, `MultiTermAttention` matches `SoftmaxAttention`.
- Provide the initial gating ablation options through a typed enum: fixed equal coefficients, learned global (per term) coefficients, and learned per-head-per-term coefficients, with configurable temperature and variance-preserving positive weights. Learned gates start uniform.
- Wire the architecture through `AttentionArchitecture`, `ModelConfig`, the factory, package exports, and repository documentation.

**Non-Goals:**
- Post-softmax term mixtures, signed/differential attention, residual structured branches, shared interaction bases, token-conditioned routing, and regularizer losses; these are later, separate changes.
- Per-layer coefficient tables inside one shared attention instance. The module does not know its layer index, and `Match3Model`/`FuzzyLogicModel` intentionally share one attention module across layers. Callers that want layer-varying learned gates can construct separate modules per layer (the composition factory already does).
- Exposing per-term score maps or term diagnostics through the public attention return; the public contract remains the aggregated attention weights.
- Changing existing task-model sharing behavior, encoder-layer APIs, or the initialization policy classes.

## Decisions

### 1. Single projection reshaped into terms, with a fused weighted QK path

`MultiTermAttention` keeps the same `nn.Linear` projections as the sibling architectures: a bias-free `query(hidden_dim → qk_dim)` and `key(hidden_dim → qk_dim)` where `qk_dim = H·r`, and a bias-free `value(hidden_dim → v_dim)`. After projecting, Q and K are reshaped per head into `M` contiguous term blocks of width `k = r / M`, producing a term view of shape `(B, N, H, M, k)`. The gate weights `π` are converted to positive variance-preserving coefficients
`α = π / max(sqrt(Σ_m π_m²), 1e-12)` (`π` a softmax over terms for learned modes, or the uniform distribution for fixed gating; the norm is clamped at a tiny positive floor rather than shifted so learned uniform gates match the fixed-equal control exactly at initialization). Each term block is scaled by `√α_m` on both Q and K, then the term axis is flattened back so `q`, `k` have width `r`.

Scores are then a single contraction over width `r`, scaled by `1/√k` (not the base `1/√r`), followed by the optional additive `score_bias`, one softmax, and value aggregation. The reason for the `1/√k` scaler is that variance-preserving coefficients satisfy `Σ_m α_m² = 1`, so the combined score has variance proportional to `k`; this is also the paper's formulation. As a check, for fixed equal gating `α_m = 1/√M`, the combined score is `(1/√(Mk)) Σ_m q_m·k_m = (1/√r) Σ_m q_m·k_m`, exactly the ordinary softmax score for concatenated projections. For `M = 1`, `k = r` and the module is identical to `SoftmaxAttention` up to class name.

This fused construction is preferred over materializing `M` separate score matrices because it does the expensive `n²` contraction once, keeps memory equal to standard attention, and makes the fixed-equal mode provably a reparameterization control. Because all coefficients are positive, folding `√α` into Q and K is valid.

### 2. Typed gating enum and gate parameter shapes

Add `TermGating` (an `Enum`) next to `AttentionArchitecture` in `compgen/models/configs.py` with members:
- `FIXED`: equal coefficients `π_m = 1/M`; no learnable gate parameters.
- `GLOBAL`: one learned logit vector varying per term and shared across heads; parameter shape `(M,)`.
- `HEAD`: one learned logit per head and term; parameter shape `(H, M)`.

For learned modes, coefficients are `softmax(gate_logits / temperature, dim=-1)` over terms, then variance-preserving normalized. Gate logits are `nn.Parameter` tensors constructed as zeros so all modes start uniform, matching the paper's `c = 0` initialization. They follow the module's `dtype`/`device`. Temperature must be finite and positive. A raw string for `gate_mode` is rejected by both the module and configuration, consistent with the model layer's enum-only selection convention.

`TermGating` is the right option set for this change because it exactly covers the paper's B2/B3 reparameterization/global-weight controls and head-specialization control at the module level, while avoiding fake layer-scoped modes that a shared module cannot honestly represent. Layer-scoped specialization remains achievable by supplying per-layer modules, and a future change can add layer-index plumbing or per-layer gate parameters if needed. An alternative — a single free-form string or a boolean `learnable` flag — was rejected because the repository requires typed enum selection and because global vs. per-head gating is a distinct scientific ablation rather than a toggle.

### 3. Constructor and validation surface

`MultiTermAttention` subclasses `BaseAttention` with the shared constructor arguments first, keeping sibling positional compatibility, then term options; for example `(hidden_dim, num_heads=1, qk_head_dim=None, v_head_dim=None, dtype=torch.float64, device="cpu", num_terms=4, term_temperature=1.0, gate_mode=TermGating.FIXED)`. It calls `super().__init__` to resolve default head dimensions and output reconciliation, then:
- rejects a non-`TermGating` `gate_mode` with `TypeError`;
- rejects `num_terms < 1`, non-finite/non-positive temperature, and `qk_head_dim % num_terms != 0` with clear `ValueError` messages;
- records `num_terms`, `term_dim = qk_head_dim // num_terms`, and sets `self.scaler = 1 / math.sqrt(term_dim)`.

No mask, dropout, or bias knobs are accepted. The module applies no general initialization scheme; the only constant-constructed parameter is the zero gate-logit tensor for learned gating. Task model initializers only touch `nn.Linear`/`nn.Embedding`, so they leave gate logits untouched and the uniform-start guarantee holds for every built model.

### 4. Config fields and factory construction

Add `AttentionArchitecture.MULTITERM = auto()` and export it through the existing public surface. Add three fields to `ModelConfig` (inherited by all task configs):
- `num_terms: int = 4`
- `term_temperature: float = 1.0`
- `gate_mode: TermGating = TermGating.FIXED`

`ModelConfig.__post_init__` type-checks `gate_mode` to reject raw strings, matching `attention`/`ffn`. Divisibility, positive term count, and temperature validity are enforced when the attention module is constructed, so existing configurations using other architectures are unaffected by their field values; they simply keep the defaults. The default `num_terms = 4` matches the paper's recommended priority configuration (`M = 4`, `k = r/4`) and fixed gating is the safe reparameterization baseline.

In `factory.py`, `build_attention(config)` keeps constructing all other architectures exactly as before, and when `config.attention is AttentionArchitecture.MULTITERM` forwards `num_terms`, `term_temperature`, and `gate_mode` to `MultiTermAttention`. An explicit conditional is preferred over adding term knobs to `BaseAttention` (which would expose irrelevant parameters to every architecture) and over argument-filtering magic (which hides configuration errors). Because `ModelConfig` is shared, the factory branch automatically works for Match3, fuzzy-logic, and composition task configurations without task-model changes.

### 5. Exports and documentation

Export `MultiTermAttention` from `compgen/models/attentions/__init__.py` and list it in that package's architecture inventory docstring. Export `TermGating` from `compgen/models/__init__.py` alongside `AttentionArchitecture` and include it in `__all__`, so config users import typed gating from the same public surface. Update `AGENTS.md` and `README.md` where attention architectures and model-layer config/factory behavior are enumerated to mention the multi-term architecture and its term/gating config fields.

### 6. Verification approach

Consistent with the repository's no-test-suite setup, verify with targeted Python checks from the repo root using `venv/bin/python`:
- Shapes and contract: output matches input shape, weights are `(B, H, N, N)`, weights rows sum to one with softmax, and returned tensors keep the configured dtype/device.
- Equivalence controls: with copied projection and value weights, fixed-equal `MultiTermAttention(M>1)` and `MultiTermAttention(M=1)` both match `SoftmaxAttention` outputs and weights within floating-point tolerance; learned modes start uniform and also match at initialization.
- Error paths: indivisible `qk_head_dim`, zero/negative/non-finite temperature, non-positive term count, raw-string `gate_mode` in module/config, and forbidden mask/dropout/bias constructor knobs all raise.
- Parameter budget: Q/K projection parameter counts equal softmax attention for the same dimensions across valid `M`; fixed gating adds no gate parameters; global adds `M`; head adds `H·M`.
- `score_bias`: non-zero bias changes weights preserving shape; upper-triangular `-inf` causal bias prevents future-token influence (composition decoder forward with causal attention).
- Config/factory: each task config constructed with `AttentionArchitecture.MULTITERM` builds task models using `MultiTermAttention`; direct import construction works; enum raw string fails.
- Gradient flow: a short backward pass on gate logits produces finite non-zero gradients for learned modes.

## Risks / Trade-offs

- **Zero-constructed gate logits touch the initialization contract** → The model-layer spec delta explicitly permits constant structural gate logits at their starting value while preserving "no initialization policy on sub-level modules"; task initializers remain untouched, and direct construction preserves the uniform start.
- **Shared attention in Match3/fuzzy-logic cannot vary gates per layer** → Document that head/global gating is module-level; per-layer specialization requires per-layer modules, which the composition factory already provides. Layer-index plumbing is deliberately out of scope.
- **`qk_head_dim` may not divide evenly by the default `M = 4`** → Construction fails with an explicit divisibility error; callers select a valid term count or head dimension. Existing softmax configs cannot regress because `num_terms` is ignored for other architectures.
- **Using the wrong score scaler would silently break equivalence** → Set `1/√term_dim` explicitly and cover fixed-equal and `M=1` equivalence against `SoftmaxAttention` with copied weights in verification.
- **Gate collapse or scale degeneracy** (terms learning identical subspaces, coefficient scale unidentifiability) → No extra diversity regularizer in this change (out of scope); gate coefficients remain observable on the module for later diagnostics, and fixed/global/head modes are compared before adding penalties.
- **Numerical stability for normalized coefficients** → Use a small epsilon inside the Euclidean norm and rely on softmax normalization; default dtype stays float64 like sibling architectures with float32 supported.

## Migration Plan

The change is additive. Existing architectures, task models, runners, and configs keep their current behavior; `ModelConfig` gains defaults only used when `MULTITERM` is selected. Rollback consists of removing the new module, enum/config/factory additions, exports, and documentation entries; no persisted data or checkpoint format changes are introduced.

## Open Questions

None.
