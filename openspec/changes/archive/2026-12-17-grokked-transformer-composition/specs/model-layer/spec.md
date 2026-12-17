# Spec Delta

## ADDED Requirements

### Requirement: GrokkedTransformer composition causal-decoder task model

The model layer SHALL provide a native PyTorch causal-decoder task model for the
GrokkedTransformer composition task, composing token and positional embeddings, a
stack of decoder blocks using the package's configurable attention modules, and a
tied language-model output head. The model SHALL expose the paper's configuration
switches: disabling LayerNorm, disabling the MLP sublayer, sharing the MLP across
layers, running the stack recurrently more than once, optional softmax re-embedding
during recurrence with a configurable temperature, an optional shared memory MLP of
configurable width, and optional out-of-distribution relation mean shift on the
output-head rows. When labels are supplied, a forward pass SHALL return the
next-token cross-entropy loss over the non-prefix target tokens; on request it
SHALL also return per-layer attention weights and per-step logits.

#### Scenario: Composition model forwards and computes loss
- **WHEN** the composition decoder model is applied to a batch of tokenized
  composition examples with prefix-masked labels
- **THEN** it returns logits of shape `(batch, sequence_length, vocab_size)` and a
  scalar cross-entropy loss whose terms cover only the non-prefix target tokens

#### Scenario: Paper switches alter the composed model
- **WHEN** the model is constructed with each supported switch enabled
  (`no_ln`, `no_mlp`, `share_mlp`, recurrence, re-embedding, shared memory, relation
  mean shift)
- **THEN** construction succeeds and the corresponding observable behavior is
  present (for example normalization removed, MLP parameters shared, the stack run
  more than once, or OOD relation output rows shifted toward the ID mean and scale)

#### Scenario: Attention weights are returned on request
- **WHEN** the composition decoder model is forward-passed with attention
  requested
- **THEN** it additionally returns one attention-weight tensor per decoder layer
  step, each shaped `(batch, heads, query, key)`

### Requirement: Composition model configuration and factory selection

The model layer SHALL provide a configuration type for the GrokkedTransformer
composition task model and a factory branch that builds it from that configuration
without the caller constructing sub-modules. The configuration SHALL carry the
model's variation knobs: attention architecture selected by a typed enum member,
head count and head dimensions, hidden width, decoder depth, MLP width, vocabulary
size and block size, dropout, normalization and layer-sharing/recurrence/memory/
relation-shift switches, and the model's initialization policy. The factory SHALL
construct the attention and feed-forward modules from the configuration and return
the composed, initialized model.

#### Scenario: Factory builds the composition model by enum
- **WHEN** the factory is given a composition configuration selecting an attention
  architecture by `AttentionArchitecture` enum member and supplying its knobs
- **THEN** it returns a ready-to-run composition decoder model reflecting every
  supplied knob

#### Scenario: Raw string is rejected for architecture selection
- **WHEN** a composition configuration supplies the attention architecture as a raw
  string instead of an enum member
- **THEN** construction fails rather than resolving the string

#### Scenario: Configuration type selects the task
- **WHEN** composition, Match3, and fuzzy-logic configurations are each passed to
  the factory
- **THEN** the factory builds the corresponding task model without a task-type
  string being supplied

### Requirement: Causal masking for shared attention architectures

The composition causal decoder SHALL enforce causality using an additive causal
score bias passed to the package's shared attention modules, so future key positions
are excluded from each query position without an attention mask argument. The
shared interaction requirement for attention weights SHALL remain unchanged: any
attention architecture accepted by the composition decoder SHALL add the causal
bias to its scores before normalization and SHALL NOT accept a separate mask
argument.

#### Scenario: Future tokens do not influence earlier outputs
- **WHEN** a composition decoder model processes two inputs that differ only at a
  token position after some earlier position
- **THEN** the earlier position's output does not change, and its attention weights
  over later key positions are excluded by the causal bias

#### Scenario: Causal bias is supplied without a mask argument
- **WHEN** the composition decoder calls a shared attention module
- **THEN** the module receives hidden states and the additive causal score bias and
  accepts no mask argument

### Requirement: GPT-2-style fresh initialization policy

The model layer SHALL provide a distinct concrete weight-initialization policy
class reproducing fresh GPT-2-style initialization: normal weights with the GPT-2
standard deviation, zero biases, and residual output projections scaled by the
inverse square root of depth scaling used by GPT-2 fresh initialization. It SHALL be
a subclass of the abstract weight-initializer base and selectable through the
composition model's configuration as a policy class, not a string.

#### Scenario: Fresh initialization is applied across the composition model
- **WHEN** the composition model is built with the GPT-2-style initializer
- **THEN** its linear and embedding weights follow the GPT-2-style distribution and
  biases are zero

#### Scenario: Policy is a class, not a string
- **WHEN** the composition model configuration supplies an initialization policy
- **THEN** it is a weight-initializer subclass and no string identifies or selects
  the scheme
