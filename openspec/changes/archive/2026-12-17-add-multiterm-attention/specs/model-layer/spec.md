# Spec Delta

## ADDED Requirements

### Requirement: Budget-neutral multi-term attention architecture

The model layer SHALL provide a sequence-composable multi-term attention architecture built on the shared configurable attention interface (head count plus independently configurable query/key and value head dimensions). For a head whose query/key dimension is `r`, the architecture SHALL split the query/key feature space into `M` equal-rank terms of dimension `k = r / M` (`M·k = r`), compute one scaled dot-product score contribution per term over the same value projection, weight the contributions by positive term coefficients, and sum them before a single softmax normalization. Construction SHALL fail when `M < 1` or when `r` is not divisible by `M`. When `M = 1`, or when `M·k = r` with fixed equal coefficients and projections equivalent to an ordinary softmax attention, the architecture's output and attention weights SHALL match ordinary softmax attention under the same configuration. The attention SHALL accept the existing hidden-state input and optional additive score bias (added to the combined scores before normalization), SHALL return the attention output and attention weights shaped `(batch, num_heads, query, key)`, SHALL apply no mask or dropout, and SHALL accept no mask, dropout, or projection-bias construction knob.

#### Scenario: Terms split a head's query/key rank
- **WHEN** the multi-term architecture is constructed with a query/key head dimension and a term count that divides it, and applied to a hidden state
- **THEN** it returns an attention output of the same shape as standard attention output and attention weights shaped `(batch, num_heads, sequence_length, sequence_length)`

#### Scenario: Indivisible term split is rejected
- **WHEN** the multi-term architecture is constructed with a query/key head dimension that is not divisible by the term count
- **THEN** construction fails rather than truncating or changing the query/key width

#### Scenario: Fixed equal split reproduces ordinary softmax attention
- **WHEN** the multi-term architecture is constructed with fixed equal coefficients and `M·k = r`, given query/key/value projections equal to a softmax attention instance of the same dimensions, and applied to the same hidden state and score bias
- **THEN** its output and attention weights match the softmax attention instance

#### Scenario: A single term reduces to softmax attention
- **WHEN** the multi-term architecture is constructed with one term and otherwise the same configuration as a softmax attention instance
- **THEN** its output and attention weights match the softmax attention instance under equivalent projections

#### Scenario: Score bias is added before normalization
- **WHEN** the multi-term architecture is applied with and without a non-zero additive score bias and all other inputs are equal
- **THEN** the attention weights differ while keeping the same shape, and an upper-triangular negative-infinite bias excludes future key positions

#### Scenario: Mask and dropout knobs are rejected
- **WHEN** any multi-term attention architecture is constructed with `dropout_rate`, `use_dropout`, `bias`, or `mask_padding_value`
- **THEN** construction fails because the parameter is not accepted

### Requirement: Multi-term coefficient gating and parameter budget

The multi-term attention architecture SHALL expose a typed gating selection with fixed equal coefficients, learned global coefficients, and learned per-head coefficients, represented by a typed enum rather than a raw string. All gating modes SHALL use softmax-normalized positive term coefficients with a configurable positive temperature and variance-preserving normalization, and SHALL keep the query/key projection parameter count equal to that of ordinary attention for the same head configuration because `M·k = r`; fixed equal gating SHALL add no learnable gate parameters, learned global gating SHALL add one coefficient parameter per term, and learned per-head gating SHALL add one coefficient parameter per head and term. Learned gate parameters SHALL start at values producing uniform, equal coefficient weights across terms before training. Gate temperature SHALL be positive and invalid values SHALL be rejected.

#### Scenario: Gating mode is selectable by typed enum only
- **WHEN** the multi-term architecture or its model configuration is constructed with a gating selection that is a raw string instead of the typed enum member
- **THEN** construction fails rather than resolving the string

#### Scenario: Fixed equal gating has no gate parameters and uniform weights
- **WHEN** the multi-term architecture is constructed with fixed equal gating
- **THEN** it exposes no learnable gate coefficient parameters and every term contributes an equal coefficient

#### Scenario: Learned gating starts uniform
- **WHEN** the multi-term architecture is constructed with learned global or learned per-head gating before any optimization step
- **THEN** its term coefficients are equal across terms, matching the equal-coefficient behavior at initialization

#### Scenario: Query/key parameter budget is independent of term count
- **WHEN** the multi-term architecture is constructed for the same hidden dimension, head count, and query/key head dimension with different term counts that each divide the query/key head dimension
- **THEN** the number of query/key projection parameters equals that of ordinary attention with the same dimensions and does not grow with the term count, while learned gating adds only the tiny per-term or per-head-per-term coefficient parameters

#### Scenario: Coefficients are positive and variance-preserving
- **WHEN** the term coefficients are computed for any supported gating mode and temperature
- **THEN** every coefficient is positive and the coefficient vector has unit Euclidean norm (up to a small numerical epsilon)

#### Scenario: Non-positive temperature is rejected
- **WHEN** the multi-term architecture is constructed with a temperature of zero or a negative value
- **THEN** construction fails

### Requirement: Multi-term attention configuration and factory selection

The model layer SHALL expose the multi-term architecture as a member of the typed attention-architecture selection enum and SHALL let a model configuration carry its term count, gate temperature, and typed gating mode. The model factory SHALL construct the multi-term attention module when that enum member is selected, forwarding the configured term count, temperature, and gating mode, so task models built through the factory use the configured multi-term architecture without the caller constructing sub-modules. Direct import and construction of the multi-term attention class SHALL remain possible. The architecture SHALL also be listed among the package's public attention exports and documented in the repository's attention-architecture documentation.

#### Scenario: Factory builds a configured multi-term attention model
- **WHEN** the factory is given a model configuration selecting the multi-term architecture enum member together with a term count dividing the head dimension, a positive temperature, and a typed gating mode
- **THEN** it returns a constructed task model whose attention modules reflect the selected term count, temperature, and gating mode

#### Scenario: Direct construction remains available
- **WHEN** the multi-term attention class is imported from the package and instantiated directly with its architecture and gating configuration
- **THEN** it constructs an attention module usable in a forward pass without the factory

#### Scenario: Documentation lists the architecture
- **WHEN** the attention package documentation and repository model-layer documentation are inspected
- **THEN** the multi-term attention architecture is described alongside the existing sequence-composable architectures

## MODIFIED Requirements

### Requirement: Model-level weight initialization
The model layer SHALL centralize weight initialization at the task-model level. The initialization schemes SHALL be classes owned by the model layer — an abstract weight-initialization policy base class with one concrete subclass per scheme (a xavier scheme, the reference truncated-normal scheme, and a no-op that preserves PyTorch's defaults) — and no string name or string-keyed mapping SHALL identify or select a scheme. A task model SHALL own a single initialization method that applies one uniform policy to the whole model it composes. Sub-level modules — attention architectures, feed-forward variants, prediction heads, task embeddings, and the encoder layer — SHALL NOT accept an initialization policy and SHALL NOT apply an initialization scheme to their weights; they keep PyTorch's default parameter initialization, except that a constant structural parameter whose value defines a fixed starting behavior (the multi-term attention gate logits) SHALL be constructed at that starting value (zeros producing uniform gates) without consulting an initialization policy.

#### Scenario: Initialization schemes live in one place
- **WHEN** the model layer is inspected for how the initialization schemes are defined
- **THEN** the schemes are defined once in the model layer's initialization module, and no attention, feed-forward, head, embedding, or task-model module contains an inline xavier-normal or truncated-normal initialization loop of its own

#### Scenario: Each scheme is a distinct class, not a string
- **WHEN** the model layer's initialization module is inspected for how a scheme is represented and selected
- **THEN** each scheme is a distinct concrete subclass of the abstract policy base class, and no string name, string type field, or string-keyed lookup is used to identify or select a scheme

#### Scenario: Only the task model initializes its modules
- **WHEN** a task model is constructed
- **THEN** exactly one initialization method applies the model's single policy across every sub-module it composes

#### Scenario: Sub-level modules carry no initialization concern
- **WHEN** any attention architecture, feed-forward variant, prediction head, task embedding, or encoder layer is inspected
- **THEN** its construction surface accepts no initialization policy and it applies no initialization scheme to its parameters, while a constant structural parameter such as multi-term gate logits starts at its specified uniform value

#### Scenario: A non-default initializer overrides the model's scheme
- **WHEN** a task model is constructed with a supplied non-default policy class
- **THEN** all of the model's Linear and Embedding parameters follow that scheme

#### Scenario: Each model applies one uniform default scheme
- **WHEN** the Match3 task model and the fuzzy-logic task model are each constructed with their default initializer
- **THEN** the fuzzy-logic task model applies the reference scheme across its whole composed model and the Match3 task model applies the xavier scheme across its whole composed model
