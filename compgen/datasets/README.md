# dataset

Dataset generation and loading, split into two independent layers:

- **`generators/`** — pure, torch-free data generation. Each task has a
  `<Task>Generator` (subclassing `generators/base.py:DatasetGenerator`) that
  takes a task-specific config, builds examples in memory, and serializes
  them to a `.jsonl` file (one JSON object per line). Nothing in this layer
  knows about PyTorch.
- **`torch_datasets/`** — reads a `.jsonl` file produced by a generator and
  exposes it as a `torch.utils.data.Dataset`, plus a `collate_fn` for
  batching/padding. Nothing in this layer knows how the data was generated.

This split means a dataset only needs to be generated once and saved to disk;
after that, training code just points a `torch_datasets` class at the file.

## Match3

**Task**: each example is a sequence of integers drawn from `{1, ..., M-1}`.
A position is labeled `1` if it takes part in at least one triple of
positions (indices may repeat, so a value can pair with itself) whose values
sum to `0 (mod M)`, and `0` otherwise. Generated sequences are bucketed by
their fraction of positive labels so a dataset covers a spread of
difficulties instead of skewing toward mostly-negative sequences.

Example record in the output `.jsonl`:

```json
{"seq": [29, 25, 7, 8, 18], "labels": [0, 0, 1, 0, 1]}
```

### Parameters (`generators/match3.py:Match3Config`)

| Parameter | Default | Description |
|---|---|---|
| `num_instances` | required | Total number of examples the generated dataset should contain. |
| `seq_len` | required | Maximum sequence length (inclusive). |
| `M` | `5` | Modulus; tokens are drawn from `{1, ..., M-1}`. |
| `min_len` | `3` | Minimum sequence length (inclusive). |
| `num_bins` | `5` | Number of positive-label-percentage buckets to balance the dataset across. |
| `max_percent_positive_target` | `40` | Generation never *targets* a denser sequence than this (actual achieved percentage can still drift above it). |
| `oversample_pool` | `5000` | Number of sequences actually generated; the rest of `num_instances` is filled by permuting these, so generation cost stays bounded even for large `num_instances`. |

### Generating a dataset file

```python
import random
import numpy as np

from compgen.datasets.generators.match3 import Match3Config, Match3Generator

random.seed(0)
np.random.seed(0)

config = Match3Config(
    num_instances=50_000,
    seq_len=35,
    M=37,
    min_len=30,
    num_bins=4,
)
Match3Generator(config).save("data/match3/train.jsonl")
```

### Loading it for training

```python
from torch.utils.data import DataLoader

from compgen.datasets.torch_datasets.match3 import Match3Dataset, match3_collate_fn

dataset = Match3Dataset("data/match3/train.jsonl")
loader = DataLoader(dataset, batch_size=64, shuffle=True, collate_fn=match3_collate_fn)
```

## Fuzzy Logic

**Task** (adapted from "Attention as a Hypernetwork"): a plain supervised
regression task, not a classification task like Match3. Each example is a
single `(input, target)` pair for one "concept" — a fuzzy DNF formula over
`num_variables` boolean variables, built by OR-ing together `num_terms`
distinct *minterms* (maximal conjunctions using every variable, e.g. `x1 AND
NOT x2 AND x3`). The input is a continuous point in `[0, 1]^num_variables`;
the formula is evaluated at that point with Zadeh fuzzy logic (`NOT(x) = 1 -
x`, `AND = min`, `OR = max`), so the target is a continuous truth value in
`[0, 1]`, not a hard boolean. Each example draws its own formula (uniformly
at random from all `2**num_variables` possible minterms) and its own input
point independently — there's no shared context between examples, and the
generator does no train/test/ood partitioning; that's left to whoever
consumes the generated data (e.g. by generating separate files with
different `num_instances`, or splitting a generated file afterward).

Each record also carries a `meta` field with a human-readable rendering of
every term in the formula (e.g. `"x_1^not(x_2)^x_3"` for a term that's
`x1 AND NOT x2 AND x3`) — handy for debugging/inspection, not used in
training.

Example record in the output `.jsonl` (`num_variables=5`, `num_terms=3`):

```json
{
  "input": [0.1, 0.9, 0.4, 0.2, 0.7],
  "target": 0.4,
  "latent": [[1, 0, 1, 0, 1], ...],
  "meta": {"term1": "x_1^not(x_2)^x_3^not(x_4)^x_5", "term2": "...", "term3": "..."}
}
```

### Parameters (`generators/fuzzy_logic.py:FuzzyLogicConfig`)

| Parameter | Default | Description |
|---|---|---|
| `num_instances` | required | Total number of examples the generated dataset should contain. |
| `num_variables` | required | Number of boolean variables a formula is defined over. |
| `num_terms` | required | Number of minterms OR'd together to form one formula. |

### Generating dataset files

```python
from compgen.datasets.generators.fuzzy_logic import FuzzyLogicConfig, FuzzyLogicGenerator

config = FuzzyLogicConfig(num_instances=50_000, num_variables=5, num_terms=3)
FuzzyLogicGenerator(config).save("data/fuzzy_logic/train.jsonl")
```

### Loading it for training

```python
from torch.utils.data import DataLoader

from compgen.datasets.torch_datasets.fuzzy_logic import FuzzyLogicDataset

# Every example has the same num_variables, so no custom collate_fn is
# needed (unlike Match3's variable-length sequences).
dataset = FuzzyLogicDataset("data/fuzzy_logic/train.jsonl")
loader = DataLoader(dataset, batch_size=64, shuffle=True)
```

## Composition (GrokkedTransformer)

**Task**: a random knowledge base of entities `<e_i>` and relations `<r_j>`; atomic
facts are `(head, relation) -> tail` and inferred facts are chains of `num_hops`
relations `(head, r1, ..., r_hop) -> tail` (two hops by default). The generator
reproduces the reference `GrokkedTransformer/composition.ipynb` split logic for
the default two-hop setting: a 5% OOD atomic holdout, ID/OOD inferred splits,
and a downsampled training-inferred set controlled by `phi` (number of training
inferred facts per ID atomic fact). Test probes carry `type` labels `id_atomic`,
`ood_atomic`, `train_inferred`, `test_inferred_iid`, and `test_inferred_ood`.
An inferred chain is ID only when all its supporting atomic edges are ID and OOD
only when all are held-out OOD; the default `num_hops=2` preserves the reference
two-hop output and dataset directory name, while larger hop counts use seeded,
bounded deterministic sampling and a `.hop<num_hops>` directory suffix.

Each record has the reference fields:

```json
{"input_text": "<e_0><r_0>", "target_text": "<e_0><r_0><e_19></a>", "type": "id_atomic"}
```

### Parameters (`generators/composition.py:CompositionConfig`)

| Parameter | Default | Description |
|---|---|---|
| `num_entities` | `2000` | Number of entity tokens. |
| `num_relations` | `200` | Number of relation tokens. |
| `out_degree` | `20` | Atomic facts generated per head entity. |
| `ood_atomic_ratio` | `0.05` | Fraction of atomic facts held out as OOD. |
| `num_hops` | `2` | Number of relation edges in each inferred chain (integer `>= 2`). |
| `test_size` | `3000` | Max probe examples sampled per probe group. |
| `phi` | `(12.6,)` | One or several inferred downsampling ratios. |
| `seed` | `42` | Seed for deterministic local RNG. |

### Generating dataset files

```python
from compgen.datasets.generators.composition import CompositionConfig, CompositionGenerator

config = CompositionConfig(
    num_entities=40, num_relations=8, out_degree=4,
    num_hops=3,  # omit for the default two-hop task
    test_size=32, phi=(0.5,), seed=42,
)
paths = CompositionGenerator(config).save("data/composition")
# -> data/composition/composition.40.8.0.5.hop3/{train,valid,test}.jsonl + vocab.json
# Two-hop datasets omit the suffix: composition.40.8.0.5/...
```

A record with `num_hops=h` contains `h + 3` tokens in total (the head entity,
`h` relation tokens, the tail entity, and `</a>`), so the experiment's
`block_size` must be at least `num_hops + 3`.

Each JSONL split starts with a `{"__meta__": ...}` header line; `vocab.json`
lists the unique special tokens.

### Loading it for training

```python
from torch.utils.data import DataLoader

from compgen.datasets.torch_datasets.composition import (
    CompositionDataset,
    make_composition_collate_fn,
)

dataset = CompositionDataset(
    "data/composition/composition.40.8.0.5/train.jsonl",
    reserved_base_vocab_size=0,   # use 50257 for paper-parity GPT-2 vocab sizing
    vocab_padding_multiple=8,
)
collate_fn = make_composition_collate_fn(
    dataset.pad_id, max_length=10, ignore_index=-100,
)
loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)
batch = next(iter(loader))
# batch has input_ids, labels (prefix/pad masked to -100), lengths,
# prefix_lengths, term_ids (ontology tokens for the contrastive loss), and types.
```

The reader tokenizes atomically from the generated vocabulary and contains no
generation logic. With `reserved_base_vocab_size > 0` the layout reserves the
GPT-2 base rows (`pad_id = reserved_base_vocab_size - 1`, dataset tokens start at
`reserved_base_vocab_size`), matching the reference added-token setup.

### On-the-fly fuzzy-logic dataset

For the reference experiment you do not need a file at all: the
`torch_datasets/fuzzy_logic_online.py` generator builds the task's function
pools in memory and samples fresh batches directly, with the reference
train/test/`id`/`ood` splits (50/50 held-out in-distribution functions, 25%
held-out conjunctions for OOD). It lives in the torch-facing layer because it
returns tensors rather than serializing JSON Lines; everything under
`generators/` stays torch-free.

```python
import torch
from compgen.datasets.torch_datasets.fuzzy_logic_online import (
    TASKS,
    FuzzyLogicOnlineGenerator,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
generator = FuzzyLogicOnlineGenerator(**TASKS["logic_4var_2term"], seed=2024)
print(generator.describe())  # {"conjunctions": 16, "train_functions": 33, ...}

batch = generator.sample(batch_size=128, seq_len=16, split="train",
                         batch_index=0, device=device)
# batch.x (128, 16, num_variables + 1), batch.y (128, 1),
# batch.latents (128, num_terms, num_variables), batch.term_ids (128, num_terms),
# batch.base_mse (128,) — the reference per-example R² denominator.
```

Sampling is deterministic per `(split, batch_index, seed)`. Supported task
configurations are listed in `TASKS`.

## ICL Compositional Tasks (Coverage Principle)

`generators/icl_composition.py` provides the four controlled compositional
task structures of the coverage-principle paper (Chang et al., arXiv:2505.20278)
as in-context-learning tasks: `TWO_HOP` (`t = f2(f1(x1, x2), x3)`),
`PARALLEL_TWO_HOP` (`t = f3(f1(x1, x2), f2(x3, x4))`), `THREE_HOP`
(`t = f3(f2(f1(x1, x2), x3), x4)`), and `NON_TREE`
(`t = f2(f1(x1, x2), x2, x3)` — `x2` reaches the output through two paths).
Each primitive function is a random mapping over the token set; a seeded
fraction (`seen_ratio`, default `0.7`) of each function's domain is marked
"seen".

### Parameters (`generators/icl_composition.py:ICLTaskConfig`)

| Field | Default | Description |
| --- | --- | --- |
| `structure` | `ICLTaskStructure.TWO_HOP` | One of `TWO_HOP`, `PARALLEL_TWO_HOP`, `THREE_HOP`, `NON_TREE` (typed enum, never a raw string). |
| `token_set_size` | `8` | Token-set size. Tokens default to single characters from `A..Z`, then `a..z`, then `0..9` (tokenizer-friendly vs. the paper's `<t_0>` markers). |
| `token_alphabet` | `None` | Optional explicit string of unique single-character tokens; must have at least `token_set_size` characters. |
| `seen_ratio` | `0.7` | Fraction of each primitive function's domain marked seen. |
| `demo_pool_size` | `64` | Candidate demonstration tuples whose primitive applications all use seen-domain inputs. |
| `id_test_size` | `32` | Unseen in-domain combinations (all primitive applications seen, combination absent from the pool). |
| `ood_test_size` | `32` | Out-of-coverage tuples with at least one unseen primitive application. |
| `seed` | `42` | Seed for the deterministic local RNG. |
| `max_enumeration` | `2000000` | Above this input-space size the generator switches from full enumeration to deterministic rejection sampling. |

### Generating task files

```python
from compgen.datasets.generators.icl_composition import (
    ICLCompositionGenerator,
    ICLTaskConfig,
    ICLTaskStructure,
)

config = ICLTaskConfig(
    structure=ICLTaskStructure.TWO_HOP,  # or PARALLEL_TWO_HOP / THREE_HOP / NON_TREE
    token_set_size=6,
    seen_ratio=0.7,
    demo_pool_size=24,
    id_test_size=8,
    ood_test_size=8,
    seed=42,
)
data = ICLCompositionGenerator(config).generate()
data.write("data/icl_composition_two_hop")
# -> task.json + demonstrations.jsonl, id_test.jsonl, ood_test.jsonl
```

Each JSON Lines split starts with a `{"__meta__": ...}` header line; every
record has `structure`, `inputs`, `output`, `intermediates` (the primitive
outputs before the final output, in composition order, for chain-of-thought
prompts), and `split`. `task.json` holds the token list, the primitive
function tables plus their seen-domain inputs, and a summary of the config.
`evaluate_task(structure, inputs, primitives)` evaluates the composed task
for any input tuple.

The generator is deterministic for a fixed config and seed, imports no
torch, and raises when the requested split sizes cannot be filled for the
chosen token-set size.

### Coverage analysis (`datasets/coverage.py`)

`coverage.py` is a task-agnostic, torch-free implementation of the coverage
framework (Defs. 3.1/3.2 and Alg. 1 of arXiv:2505.20278) over observed
`(inputs, output)` pairs of equal length:

- **Functional k-equivalence**: subsequences `a, a'` at an index set `I` with
  at least `k` distinct shared-complement co-occurrences in the observed set
  and consistent outputs across every shared context.
- **Substitution graph**: inputs connected when they share a complement and
  their `I`-subsequences are functionally k-equivalent in the observed set.
- **k-coverage**: inputs connected to at least one observed input; **k-cutoff**
  for a query: the largest `k ∈ [1, max_k]` at which the query lies in
  k-coverage (0 when outside 1-coverage, plus a `covered_at_k_max` flag when
  still covered at the cap).

```python
from compgen.datasets.coverage import compute_coverage, compute_cutoffs

observed = [
    (("A", "C"), 0),
    (("B", "C"), 0),
    (("A", "D"), 1),
    (("B", "D"), 1),
    (("B", "E"), 1),
]
print(sorted(compute_coverage(observed, k=1)))
# [('A', 'C'), ('A', 'D'), ('A', 'E'), ('B', 'C'), ('B', 'D'), ('B', 'E')]
for item in compute_cutoffs(observed, [("A", "E"), ("A", "A")], max_k=4):
    print(item)
# QueryCoverage(query=('A', 'E'), k_cutoff=2, covered=True, covered_at_k_max=False)
# QueryCoverage(query=('A', 'A'), k_cutoff=0, covered=False, covered_at_k_max=False)
```

`compute_coverage` and `compute_cutoffs` take an optional `sequence_length`
(otherwise inferred and validated from the inputs and queries). The coverage
is computed by a lazy breadth-first traversal of the substitution graph from
the observed inputs rather than materialising the full input space, so it
applies unchanged to any sequence length and token alphabet.

#### Equivalence evidence (`compute_coverage_evidence`)

`compute_coverage_evidence(observed, k, sequence_length=None)` is an opt-in
task-agnostic API that reports the witness evidence behind functional
k-equivalence. It returns a deterministically ordered tuple of
`CoverageEvidence` records, sorted by `(subset_indices, subsequence_a,
subsequence_b)`, with one record per non-identical subsequence pair having at
least `k` shared-complement contexts and agreeing outputs in every shared
context:

| Field | Meaning |
| --- | --- |
| `subset_indices` | Sorted index subset `I` being substituted |
| `subsequence_a`, `subsequence_b` | Canonically ordered pair (`subsequence_a <= subsequence_b`) |
| `shared_complements` | Sorted complement contexts whose outputs agree for both subsequences |
| `matching_count` | Number of shared complements (`len(shared_complements)`) |
| `witness_pairs` | Full observed sequence pairs reconstructed for each sorted complement, aligned one-to-one with `shared_complements` |

Pairs with fewer than `k` shared complements or any conflicting shared-complement
output are omitted. Empty observed input returns an empty tuple; invalid `k`
and inconsistent sequence lengths raise `ValueError`. Existing `compute_coverage`
and `compute_cutoffs` calls are unchanged and do not pay this cost. Because
evidence enumerates all subsets and subsequence pairs, it can grow
combinatorially; request it only when witnesses are needed.

```python
from compgen.datasets.coverage import compute_coverage_evidence

observed = [
    (("A", "C"), "1"),
    (("B", "C"), "1"),
    (("A", "D"), "1"),
    (("B", "D"), "1"),
]
evidence = compute_coverage_evidence(observed, k=2)
print(evidence[0])
# CoverageEvidence(subset_indices=(0,), subsequence_a=('A',), subsequence_b=('B',),
#                  shared_complements=(('C',), ('D',)), matching_count=2,
#                  witness_pairs=((('A', 'C'), ('B', 'C')), (('A', 'D'), ('B', 'D'))))
```
