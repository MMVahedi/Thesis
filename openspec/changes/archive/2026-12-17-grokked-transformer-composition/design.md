# Design

## Context

See `proposal.md` for motivation and the delta specs for behavioral requirements.
The reference repository (`../GrokkedTransformer`) is a research codebase built on
forked `transformers` and `simpletransformers`:

- `composition.ipynb` generates the dataset: entities `<e_i>`, relations `<r_j>`,
  atomic facts `(h, r) -> t`, two-hop inferred facts `(h, r1, r2) -> t`, a 5% OOD
  atomic holdout, ID/OOD inferred splits, and downsampled inferred-fact ratios
  `phi` in `[18, 12.6, 9, 7.2, 5.4, 3.6]`. Records contain `input_text`,
  `target_text` (prefix + answer + `</a>`), and `type`; each dataset directory also
  has a `vocab.json`.
- `main.py` trains a freshly initialized GPT-2 causal LM on `target_text` with
  prefix positions masked out of the labels. The README main command uses block
  length 10, batch 512, lr `1e-4`, 1.5M steps, constant-with-warmup schedule, fp16,
  fresh init, added tokens, checkpoints every 50k steps, and dense early checkpoints
  every 2k steps through 40k. Dataset choice, weight decay, and `n_layer` are
  command arguments.
- The forked `modeling_gpt2.py` adds switches: `no_ln`, `no_mlp`, `share_mlp`,
  `add_recurrence` (run the stack twice), `re_embed` (softmax re-embedding on the
  second pass), `add_memory` (shared memory MLPs), and `relation_mean_shift`
  (shift OOD relation rows of the output head toward ID mean/scale between steps).

This repository has a different structure: one PyTorch package under `compgen/`,
provider-agnostic config/factory with typed enums, reusable training/tracking
layers, and gitignored run artifacts. The model-layer attention contract has
bias-free projections and rejects mask arguments and bias flags, and the existing
spec already calls for an optional additive `score_bias` on shared attention
modules. The composition decoder therefore cannot be a line-for-line clone of the
HF GPT-2 block; it is a native GPT-2-style decoder composed from the package's
attention modules.

## Goals / Non-Goals

**Goals:**

- Reproduce the reference composition data-generation semantics with deterministic,
  torch-free JSON Lines output and a paired torch reader.
- Implement a native PyTorch GPT-2-style causal-decoder task model that supports
  the paper's model switches and plugs into the existing config/factory.
- Provide a full paper-scale runnable experiment and a configurable method
  comparison over attention architectures and the attention-code contrastive term.
- Reuse the package's training/tracking conventions, adding only the step-based
  training support the long-running experiment requires.

**Non-Goals:**

- Porting the `comparison` or `complex_reasoning` tasks.
- Vendoring or depending on HuggingFace `transformers` or `simpletransformers`, or
  bit-for-bit parity with HF GPT-2 parameter initialization/architecture.
- Porting the logit-lens/causal-tracing scripts or LLM prompt-evaluation notebooks.
- Choosing/tuning final method-comparison hyperparameters beyond making them
  configurable.

## Decisions

### Dataset representation and generator

- Add `compgen/datasets/generators/composition.py` with a frozen dataclass config:
  `num_entities=2000`, `num_relations=200`, `out_degree=20`, `ood_atomic_ratio=0.05`,
  `test_size=3000`, `phi` (one or several downsampling ratios), and `seed`.
  Implement the notebook's exact seeded sampling (`np.random.choice`,
  `np.random.uniform`, `np.random.randint`) in pure Python/NumPy.
- Each `phi` produces a dataset directory with `train.jsonl`, `valid.jsonl`,
  `test.jsonl`, and `vocab.json`, matching the repository's JSONL convention while
  preserving the reference record fields (`input_text`, `target_text`, `type`).
  `test.jsonl` concatenates probe groups in the reference order: `id_atomic`,
  `ood_atomic`, `train_inferred`, `test_inferred_iid`, `test_inferred_ood`.
  Vocabulary is the unique ordered list of entity/relation/special tokens.
- Train is `id_atomic + ood_atomic + downsampled train_inferred`; valid is the
  sampled `test_inferred_ood`; the generator returns/saves the exact counts so they
  can be asserted in smoke tests.
- Add `compgen/datasets/torch_datasets/composition.py`: reads JSONL only, builds an
  explicit token map from `vocab.json`, tokenizes by splitting records into known
  special tokens (all dataset strings are concatenations of `<...>` tokens, so no
  BPE is needed), and forms labels with prefix and padding masked to `-100`.
  Batches carry `input_ids`, `labels`, per-example `lengths`, and `term_ids`.
- **Vocabulary sizing:** the reference tokenizer reserves the full GPT-2 base
  vocabulary before adding the composition tokens, so the softmax normalization
  spans ~52k rows even though only ~2.2k are ever targets. The reader/model config
  exposes `reserved_base_vocab_size` (default `50257` for the paper-parity preset,
  `0` for compact smoke tests) and pads total vocab to a configurable multiple
  (default `8`, matching `resize_token_embeddings(..., pad_to_multiple_of=8)`).
  Dataset tokens map to ids after the reserved base rows. This preserves the
  reference output-softmax structure without requiring the GPT-2 tokenizer.
- **Term identities:** `term_ids` are the ids of the ontology tokens (`<e_i>`,
  `<r_j>`) in the example's input plus answer token, padded to the maximum term
  count; special punctuation (`<mask>`, `<sep>`, `<a>`, `</a>`, `<q>`, `</q>`) is
  excluded. They are passed through unchanged to the shared-term contrastive loss.

### Native causal-decoder model

- Add a `CompositionConfig` dataclass in `compgen/models/configs.py` and a factory
  branch in `compgen/models/factory.py`. Fields: vocab/block-size/reserved-base
  sizing, hidden width, decoder depth, heads and head dims, MLP inner width,
  dropout, attention architecture enum, `use_norm` (inverted into `no_ln` where
  appropriate), `no_mlp`, `share_mlp`, `add_recurrence`, `re_embed`,
  `re_embed_temp`, `add_memory`, `memory_dim`, `relation_mean_shift`,
  `initializer` (GPT-2-style fresh policy by default), plus an optional list of
  relation id ranges for mean shift. The factory constructs one attention module
  per decoder layer from the same architecture enum (so layers have independent
  weights), and constructs the MLP/rebuilds the stack according to the switches.
- Add `compgen/models/tasks/composition.py`: embeddings (`wte` dataset vocab rows,
  `wpe` learned positions), causal decoder blocks (pre-LN attention and MLP with
  residuals; LayerNorm/MLP omitted or shared per switches), final LayerNorm, tied
  output head. The forward accepts `input_ids` and optional `labels`; it returns
  logits and shifted next-token cross-entropy over labels not equal to `-100`
  (so prefix and pad positions are ignored). `return_attention` returns every
  layer-step's `(B, H, N, N)` weights. `add_recurrence` runs the same block list
  twice; on the second pass `re_embed` adds
  `softmax(temp * hidden @ wte.T) @ wte` to the hidden state.
  `share_mlp` uses one MLP instance for all layers; `add_memory` uses half as many
  shared memory MLPs interleaved across the stack in the reference pattern.
  `relation_mean_shift` is exposed as a model method called by the training step
  to shift output-head rows for configured OOD relation ids toward the ID mean/std
  (the task model itself does not run optimizer-time mutation automatically).
- **Causal attention:** extend the shared attention modules'
  `forward(hidden_states, score_bias=None)` to add an optional additive score bias
  (already required by the model-layer spec but missing from the current
  softmax/linear implementations). The composition decoder builds an additive
  upper-triangular `-inf` bias and passes it as `score_bias`; no mask argument is
  added. This keeps the attention contract intact while enabling causal decoding.
- **Initialization:** add a concrete `GPT2Initializer` subclass to
  `compgen/models/initialization.py`: normal weights std 0.02, zero biases, and
  residual output projections scaled by `1 / sqrt(2 * num_layers)` (as in fresh HF
  GPT-2 init). It is selected as a policy class on the config.
- **Deliberate divergence from HF GPT-2:** package attention modules use bias-free
  Q/K/V/out projections and no attention bias; the composition model uses the
  package's attention implementation rather than copying HF Conv1D projections.
  This means the baseline is "our native implementation of the paper's model
  configuration" rather than a bit-identical HF GPT-2. The design accepts this to
  keep one attention contract across baseline and method variants; if numbers track
  the paper qualitatively (memorization then grokking) the comparison remains valid.
  Position embeddings are learned over `block_size` (10) positions; the reference
  allocates 1024 but only uses the first 10, so used-position behavior matches.

### Training engine extension

- Add a step-based entry point in `compgen/training/loop.py` (alongside `fit`) that
  runs a caller-supplied infinite/cycling batch iterator for `max_steps` optimizer
  steps. It reuses the same optimizer/scheduler resolution, seeding, device
  movement, gradient clipping, tracking, and step-function contract as `fit`.
- Add callbacks/hooks for periodic evaluation and checkpointing: `eval_every_steps`
  over named evaluation sets; `checkpoint_every_steps`; `dense_checkpoint_interval`
  and `dense_checkpoint_until` (writing checkpoints at step multiples up to the
  limit, then continuing the regular cadence); and a `checkpoint_fn` or checkpoint
  payload saving model plus optimizer/scheduler state. Evaluation and checkpoint
  events record the global step; metrics are logged through `compgen.tracking`.
- This is additive; the existing epoch-based `fit` behavior stays unchanged.

### Experiment runner and method comparison

- Add `compgen/runners/grokked_composition/` with `config.py`, `step.py`, `run.py`,
  `__main__.py` (mirroring the fuzzy-logic runner). The runner exposes one
  `ExperimentConfig` covering dataset generation/loading, model, optimization,
  training cadence, runtime, and comparison variants; resolves defaults, writes the
  resolved config JSON into a fresh UUID result directory, prints the directory, and
  writes variant metrics/history/summary there.
- **Paper-scale preset/defaults:** block size 10; train/eval batch 512; lr 1e-4;
  warmup 2000; constant schedule after warmup; AdamW weight decay 0.01; fp16;
  `max_steps=1_500_000`; fresh init; added vocabulary tokens; `save_step=50_000`;
  `save_step_dense=40_000` with interval 2_000; evaluate and predict during
  training; composition dataset defaults with `num_entities=2000`,
  `num_relations=200`, `phi=12.6`, and layer count exposed (documented default 4
  matching the common paper setup; configurable). The runner also accepts a smaller
  smoke configuration for quick verification without changing code.
- Loss uses the package's `combined_loss` with the task cross-entropy loss and the
  selected representation of the final decoder layer's attention. Attention weights
  are gathered per example at the index of its last non-pad token (`</a>`, the final
  response token) so padded positions do not leak into the representation. The three
  representations mirror the fuzzy-logic experiment: `matrix` (full flattened
  attention at that position across heads/keys), `row` (that token's attention row
  over key positions across heads), `code` (that token's attention to itself across
  heads, default). `term_ids` come from the reader; temperature and
  `match_position` are passed through `combined_loss`.
- Evaluation step computes validation loss and exact-match accuracy by greedy
  decoding from the prefix up to `</a>` (or max generation length) and test probe
  accuracy broken down by probe `type`. Checkpoints are saved in the reference
  folder naming (`checkpoint-<step>`) with model/optimizer/scheduler state; the
  runner tracks each variant through `compgen.tracking`.
- Comparison variants are configured as a list of `{attention: enum member,
  contrastive_lambda, contrastive_representation, temperature, positive_match}`
  entries; all other settings are shared. Each variant writes its own run directory
  (or a per-variant subdirectory inside a UUID invocation directory) and an
  aggregate summary lists the variant names and final metrics. Sequential execution
  is sufficient for this change.

## Risks / Trade-offs

- **Baseline numbers may differ from the paper** because package attention modules
  differ from HF GPT-2 (bias-free projections, custom block assembly, learned
  position embeddings only over 10 positions). Mitigation: keep the paper switches
  and training recipe faithful, log the exact resolved config, and validate that the
  composition task exhibits the expected learn-then-generalize behavior before
  comparing variants.
- **Full paper-scale runs are long and GPU-dependent** (1.5M steps, batch 512).
  Mitigation: step-based checkpoints/evaluation are periodic and resumable, all
  artifacts are gitignored, a tiny smoke config verifies the pipeline first, and
  acceptance verification uses a reduced-step GPU run of the paper-scale
  model/training configuration.
- **Vocabulary sizing affects the softmax denominator.** Reserving 50,257 base rows
  matches the reference structure but costs output-head memory/time; compact mode
  aids smoke tests. Mitigation: expose `reserved_base_vocab_size` and use the
  paper-preset value only for reference runs.
- **Causal masking of non-softmax attention architectures.** Adding a `-inf` score
  bias works for softmax normalization but for unnormalized linear attention the
  masked future scores must be zeroed rather than left as `-inf`. Mitigation: define
  the causal bias contract per architecture in the attention implementation (a
  causal mask helper that softmax architectures consume as additive `-inf` and
  unnormalized architectures consume as a 0/1 or `-inf`-safe transform), and test
  causality for each architecture used in comparisons.
- **Step-based engine extension could drift from `fit` conventions.** Mitigation:
  share optimizer/scheduler/tracking/seed helpers and keep the epoch-based path
  untouched with its own tests.
- **Reembedding/memory switches are under-specified in the paper's text relative to
  the forked code.** Mitigation: follow the forked code's implementations directly
  (`re_embed` softmax over `wte`, memory MLP placement from
  `GPT2ModelWithMemory`) and expose switches so unintended behavior can be turned
  off.

## Migration Plan

No migration needed: this change is additive. New modules and factory branch are
introduced alongside existing tasks; existing Match3 and fuzzy-logic behavior and
the epoch-based training loop are unchanged. Rollback is deleting the new runner,
generator/reader, task model/factory branch, and training/attention additions.
