# Design

## Context

The composition task is split into three cooperating layers: the torch-free
generator in `compgen/datasets/generators/composition.py` constructs atomic and
inferred facts and writes JSONL splits, the torch reader in
`compgen/datasets/torch_datasets/composition.py` tokenizes generic
`<token><token>...` texts, and the experiment runner in
`compgen/runners/grokked_composition/` wires dataset generation, model config,
training, and probe evaluation. The reader and causal decoder are already
length-agnostic; the two-hop assumption lives mainly in the generator's nested
`entity -> r1 -> middle -> r2 -> tail` loop and its documentation, plus the
experiment config/CLI dataset settings and directory naming.

## Goals / Non-Goals

**Goals:**
- Add `num_hops` with default `2` to the generator, experiment config, and CLI.
- Preserve exact default two-hop generation, including seeded RNG behavior and
  existing dataset directory names.
- Generate arbitrary multi-hop inferred chains deterministically without
  exhaustive enumeration scaling exponentially with hop count.
- Keep probe labels and experiment metrics compatible for all hop counts.

**Non-Goals:**
- Changing the causal-decoder model architecture, training objective, or reader
  tokenization logic (they already support longer sequences).
- Introducing mixed-depth datasets that contain several hop lengths at once.
- Changing atomic-fact semantics or the paper's default two-hop configuration.

## Decisions

- **Hops mean relation edges in inferred facts.** An inferred chain with
  `num_hops = h` is `(head, r1, ..., rh) -> tail`, encoded as a prefix of the head
  entity plus `h` relation tokens and a target appending the final tail and
  `</a>`. Atomic facts stay single-edge examples. Require an integer `num_hops >= 2`;
  `1` would duplicate atomic facts.
- **Default two-hop path stays byte-for-byte compatible.** Branch on
  `num_hops == 2` inside the generator and retain the existing loops and RNG call
  ordering. This guarantees seeded reference datasets are unchanged.
- **Higher hops use deterministic direct path sampling.** A chain is ID only if
  every constituent atomic edge is ID, and OOD only if every edge is OOD; mixed
  chains are excluded as in the reference. For `num_hops > 2`, build separate ID
  and OOD adjacency maps and sample chains by seeded random walks restricted to
  the appropriate edge set, targeting the existing train/test/valid counts rather
  than enumerating the full `out_degree ** num_hops` space. Use the local
  `RandomState(seed)` and deduplicate chains so results are deterministic. Handle
  exhausted graphs by producing fewer records, as `_choose` already does.
- **Probe types remain unchanged.** Continue emitting `id_atomic`, `ood_atomic`,
  `train_inferred`, `test_inferred_iid`, and `test_inferred_ood` records; the
  existing probe loop in the runner already discovers types present in the test
  set and should just inherit longer prefixes.
- **Dataset directories preserve the legacy name for two hops.** Keep
  `composition.<entities>.<relations>.<phi>` for `num_hops == 2`; for other hop
  counts include a hop marker, e.g.
  `composition.<entities>.<relations>.<phi>.hop<num_hops>`, so generated data at
  different depths cannot collide or be silently reused.
- **Validate sequence capacity in the experiment config.** A record has
  `1 (head entity) + num_hops (relations) + 1 (tail) + 1 (</a>) = num_hops + 3`
  tokens. Reject experiment configs with `block_size < num_hops + 3`; generator
  tests can additionally verify generated target lengths fit the configured
  block size used by the runner.

## Risks / Trade-offs

- **OOD chains become rare at larger hops** → sampling walks directly within the
  OOD edge subgraph avoids rejection-sampling cost; if the subgraph has fewer
  chains than `test_size`, existing selection logic returns the available subset.
- **Sampled multi-hop chains are not an exhaustive reference enumeration** →
  default two-hop remains exact; for `>2` hops we document seeded determinism and
  bounded generation, which is the practical requirement for experiments.
- **Existing callers/tests expecting two-hop records** → default behavior and
  directory naming are unchanged, and a regression test compares default output
  against current records.
- **Silent truncation with longer prefixes** → explicit `block_size` validation
  and a test covering the exact token-length bound.

## Migration Plan

No persisted files or APIs are broken: `num_hops=2` remains the default and reuses
existing dataset directories. Callers may opt into multi-hop runs by setting
`num_hops`/`--num-hops` and using distinct dataset/output directories. No rollback
migration is required beyond leaving the new option at its default.
