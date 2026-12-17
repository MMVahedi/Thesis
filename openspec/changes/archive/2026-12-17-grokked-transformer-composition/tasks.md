# Tasks

## 1. Composition dataset generator and reader

- [x] 1.1 Add `compgen/datasets/generators/composition.py` with a config dataclass (`num_entities`, `num_relations`, `out_degree`, `ood_atomic_ratio`, `test_size`, `phi`, `seed`) implementing the reference notebook's KB, atomic/inferred fact, ID/OOD, and downsampling logic without importing torch; verify by importing the module in a clean Python process and generating a tiny config twice with the same seed and diffing outputs.
- [x] 1.2 Implement train/valid/test JSON Lines serialization (`input_text`, `target_text`, `type`), reference probe-type ordering, and `vocab.json` output; verify generated files contain the expected split categories and record fields for a tiny config.
- [x] 1.3 Add `compgen/datasets/torch_datasets/composition.py` that reads only the generated JSONL/vocab, builds the explicit token map with reserved-base/padding vocabulary sizing, masks prefix and padding labels to `-100`, and collates batches with `input_ids`, `labels`, `lengths`, and `term_ids`; verify batches are deterministic for a fixed seed and masked labels contain only answer-token targets.
- [x] 1.4 Document the composition generator/reader configuration and usage examples in `compgen/datasets/README.md`; verify the documented tiny generation/loading command runs from the repository root.

## 2. Causal attention support for shared architectures

- [x] 2.1 Extend the shared attention modules (starting with softmax and linear, plus any other comparison architecture used by the decoder) to accept an optional additive `score_bias` added to scaled scores before attention computation, with per-architecture causal-safe handling of `-inf`/future positions; verify existing attention calls with no bias remain numerically unchanged and bias changes outputs only at attended positions.
- [x] 2.2 Ensure the composition decoder can pass a causal mask as `score_bias` without adding a mask argument or projection-bias flags; verify causality by feeding two sequences differing at a later token and confirming earlier-position outputs are identical.

## 3. Native composition causal-decoder model

- [x] 3.1 Add a `GPT2Initializer` concrete subclass to `compgen/models/initialization.py` implementing normal(0.02) weights, zero biases, and depth-scaled residual output projections; verify weights/biases match expected statistics on a small model.
- [x] 3.2 Add a `CompositionConfig` dataclass to `compgen/models/configs.py` carrying vocabulary/block sizing, widths, depth, heads, dropout, attention enum, paper switches (`no_ln`/norm, `no_mlp`, `share_mlp`, recurrence, re-embedding, memory, relation mean shift), relation id ranges, and initializer policy; verify raw-string attention selection is rejected.
- [x] 3.3 Implement `compgen/models/tasks/composition.py`: token/position embeddings, causal decoder blocks using caller/factory-constructed package attention modules, MLP variants (normal, disabled, shared, memory), final norm, tied output head, recurrence with optional softmax re-embedding, relation-mean-shift method, shifted cross-entropy over non-ignored labels, and optional returned per-layer attention weights; verify forward shapes, loss ignores prefix/padding, and every switch constructs and runs.
- [x] 3.4 Add the factory branch for `CompositionConfig` in `compgen/models/factory.py` constructing per-layer attention and MLP/memory modules from enum/config; verify factory-built models reflect each knob and existing Match3/fuzzy-logic factory tests still pass.
- [x] 3.5 Update `AGENTS.md` and the root `README.md` model-layer documentation for the new task model/config/factory branch and initializer if the documented layout changes; verify every documented path exists.

## 4. Step-based training engine extension

- [x] 4.1 Add a step-based training entry point to `compgen/training/loop.py` sharing optimizer/scheduler resolution, seeding, device placement, gradient clipping, tracking, and the step-function contract, cycling/streaming batches up to `max_steps`; verify an exact step count, deterministic metrics for fixed seed, and that existing epoch-based `fit` behavior is unchanged.
- [x] 4.2 Add periodic evaluation and checkpointing support to step-based training: `eval_every_steps` over named eval sets, regular checkpoint interval, dense early checkpoint interval/upper bound, and checkpoint state saving model plus optional optimizer/scheduler; verify evaluation/checkpoint step labels and dense-then-regular cadence produce restorable checkpoints.
- [x] 4.3 Update `compgen/training/README.md` with the step-based API, cadence options, and a runnable example; verify the documented example runs.

## 5. Composition experiment runner: baseline training and evaluation

- [x] 5.1 Add `compgen/runners/grokked_composition/config.py` with dataset generation/loading options, model config, optimizer/schedule/precision/batch/step-limit defaults matching the paper main command (block size 10, batch 512, lr 1e-4, warmup 2000, constant schedule, weight decay 0.01, fp16, 1.5M steps, fresh init, added tokens, checkpoint cadence 50k/2k@40k, default composition dataset with configurable layer count), runtime/output options, and variant list; verify resolved config JSON persists all defaults and overrides.
- [x] 5.2 Add `compgen/runners/grokked_composition/step.py` implementing the training/eval loss step, prefix-masked next-token objective, relation-mean-shift hook when enabled, and exact-match/probe metrics; verify finite loss and correct metric keys on a tiny batch.
- [x] 5.3 Add `compgen/runners/grokked_composition/run.py` and `__main__.py` composing generator/reader, model factory, step-based training, periodic evaluation, greedy-decoding prediction, per-probe-type accuracy, URL-safe UUID result directory, config/history/metrics/summary writing, and `compgen.tracking` logging; verify a tiny smoke config runs end to end from the repository root and prints the result directory containing all artifacts.
- [x] 5.4 Document the composition runner commands (smoke and paper-scale presets, dataset reuse/generation) in a runner README and update root docs/AGENTS runner list; verify documented smoke command runs.

## 6. Method comparison variants

- [x] 6.1 Add variant configuration and sequential execution to the runner so each variant shares data/optimizer/model settings and varies only typed attention architecture and contrastive settings; verify a two-variant smoke run produces distinct per-variant artifacts and an aggregate summary.
- [x] 6.2 Add response-token final-layer attention representation extraction (`code` default, `row`, `matrix`) gathering at each example's final non-pad response token and combine the shared-term contrastive loss with the task loss using dataset `term_ids`, temperature, and positive-matching mode; verify zero coefficient reduces exactly to task loss, positive coefficient adds the term, and each representation has the expected feature dimension.
- [x] 6.3 Document comparison-mode configuration and metrics in the runner README; verify a documented smoke comparison command runs and writes contrastive diagnostics.

## 7. Integration and paper-scale verification

- [x] 7.1 Run the full smoke integration check (tiny generated dataset, tiny model, few steps, comparison mode) and verify checkpoints, metrics, history, config, summary, and tracking artifacts are all produced without errors.
- [x] 7.2 Run a reduced-budget GPU baseline using the paper-scale composition model/training configuration (paper preset model widths, reserved GPT-2 vocabulary layout, fp16, batch 512, optimizer/schedule) with a reduced step limit and matching checkpoint/evaluation cadence; verify checkpoints, validation/test metrics, probe-type breakdown, and run summary are produced.
- [x] 7.3 Run configured method-comparison variants (e.g., softmax/linear attention × zero/positive contrastive coefficient) at a reduced GPU budget after the baseline and verify each variant's metrics/artifacts are written for assessing whether our attention/contrastive changes help training.
