# Proposal

## Why

The GrokkedTransformer composition task currently hard-codes inferred facts as
two-hop chains, so the experiment cannot study how attention and contrastive
objectives behave as reasoning depth increases. Making the chain length a
configurable hop count lets us run multi-hop composition experiments without
maintaining a separate generator or model.

## What Changes

- Add a configurable `num_hops` option to the composition dataset generator,
  defaulting to `2` so existing two-hop datasets remain unchanged. Inferred facts
  become deterministic `num_hops`-hop chains over the atomic knowledge base, with
  their supporting atomic facts checked against the ID/OOD partition.
- Propagate `num_hops` through the GrokkedTransformer experiment configuration and
  CLI (`--num-hops`), include it in dataset directory naming for non-default hop
  counts, and validate that the configured `block_size` can hold generated
  sequences.
- Keep probe categories and metric reporting works for any configured hop count:
  atomic probes remain `id_atomic`/`ood_atomic`, and inferred probes remain
  `train_inferred`/`test_inferred_iid`/`test_inferred_ood`.
- Update the composition dataset and experiment documentation/specs.
- For higher hop counts, bound generation cost deterministically if enumerating all
  chains would be impractical, while preserving the reference two-hop behavior
  exactly.

## Capabilities

### New Capabilities

### Modified Capabilities

- `dataset-layer`: composition generator supports a configurable inferred chain
  length (hop count) with defaults that preserve two-hop reference datasets and
  deterministic generation.
- `grokked-transformer-composition-experiment`: experiment configuration and CLI
  expose the hop count, resolve hop-aware dataset directories, validate sequence
  length compatibility, and keep probe-based evaluation working for multi-hop data.

## Impact

- `compgen/datasets/generators/composition.py`
- `compgen/datasets/torch_datasets/composition.py` (no generation changes expected;
  verify tokenization/term handling works for longer variable prefixes)
- `compgen/runners/grokked_composition/config.py`, `run.py`, `__main__.py`
- `compgen/runners/grokked_composition/README.md`, `compgen/datasets/README.md`
- Existing two-hop datasets, default configuration, and current experiment
  behavior remain compatible; default `num_hops=2` reproduces reference output.
