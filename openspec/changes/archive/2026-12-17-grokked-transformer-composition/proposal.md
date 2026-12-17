# Proposal

## Why

The GrokkedTransformer paper studies grokking on implicit reasoning tasks such as
composition, and shows that training setup and architecture choices affect
generalization. The repository currently has no native implementation of that
task, dataset, or experiment, so our attention architectures and
attention-code contrastive objective cannot be evaluated against it. Porting the
composition task into the package gives us a clean, reusable baseline and a
direct way to test whether our methods help training.

## What Changes

- Add a torch-free composition dataset generator under
  `compgen/datasets/generators/composition.py` that reproduces the reference
  notebook's KB/split generation (atomic and inferred facts, ID/OOD splits,
  downsampled inferred-fact ratios, train/valid/test/probe outputs, and vocab)
  and writes JSON Lines following the package's dataset-layer convention. Add a
  paired torch reader under `compgen/datasets/torch_datasets/composition.py`
  that exposes tokenized examples and term identifiers for contrastive training.
- Add a native PyTorch GrokkedTransformer composition task model and config/factory
  support in the model layer: a fresh-initialized GPT-2-style causal decoder with
  the paper's switches (no LayerNorm, MLP on/off/shared, weight sharing/recurrence,
  re-embedding, shared memory, relation mean shift), using the package's
  configurable attention modules and a fresh GPT-2-style initializer.
- Add a runnable experiment under `compgen/runners/grokked_composition/` that
  reproduces the paper's main composition training configuration at full scale
  (1.5M steps, batch 512, learning rate 1e-4, AdamW, warmup, fp16, periodic
  checkpoints/evaluation/prediction, tracking through `compgen.tracking`, and
  per-split metrics), plus a method-comparison mode that varies the attention
  architecture and adds the response-token attention-code contrastive term.
- Extend the shared training engine with the step-based training, evaluation
  cadence, and checkpointing behavior the full-scale experiment needs.

## Capabilities

### New Capabilities

- `grokked-transformer-composition-experiment`: runnable baseline experiment
  reproducing the paper's composition training/evaluation setup at paper scale,
  plus configurable model variants that apply the package's attention
  architectures and the response-token attention-code contrastive term.

### Modified Capabilities

- `model-layer`: adds the GrokkedTransformer composition causal-decoder task
  model, its configuration/factory branch, the GPT-2-style fresh initializer, and
  decoder causal attention support using the shared attention modules.
- `dataset-layer`: adds the composition task's offline JSON Lines generator and
  matching torch dataset reader, including ID/OOD/probe splits, vocabulary, and
  per-example term identifiers.
- `training-layer`: adds step-based training with mid-run evaluation and
  checkpoint cadence, needed by the paper-scale experiment.

## Impact

- New files under `compgen/datasets/generators/`, `compgen/datasets/torch_datasets/`,
  `compgen/models/tasks/`, and `compgen/runners/grokked_composition/`; updates to
  model configs/factory/initialization/attention support, dataset docs, and the
  training engine.
- No new deep-learning framework or external training dependency: implementation
  stays in PyTorch and composes the existing training and tracking layers.
- Full paper-scale runs are GPU/long-running and produce gitignored checkpoints,
  metrics, and tracked artifacts; data generation remains deterministic per seed.
