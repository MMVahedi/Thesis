"""Task-agnostic k-coverage and k-cutoff analysis (coverage principle).

Implements the formal framework of "The Coverage Principle: A Framework for
Understanding Compositional Generalization" (Chang et al., arXiv:2505.20278,
ICLR 2026) for arbitrary fixed-length discrete-sequence tasks:

* **Functional k-equivalence (Def. 3.1)** — subsequences ``a, a'`` at an index
  set ``I`` are functionally k-equivalent in the observed set ``D`` iff they
  have at least ``k`` distinct shared-complement co-occurrences in ``D`` and
  agree on the output in every shared context.
* **Substitution graph (Def. 3.2)** — vertices are all input sequences; an edge
  joins two inputs that share a complement and whose ``I``-subsequences are
  functionally k-equivalent in ``D`` (for any complement context).
* **k-coverage** — the set of inputs connected to at least one observed input.
* **k-cutoff** — for a query, the largest ``k`` at which it lies in the
  k-coverage of ``D`` (0 when outside 1-coverage).

The analysis uses only plain token sequences and their output tokens (no
task-structure or model knowledge), imports no torch, and is deterministic.
The k-coverage is computed by a lazy breadth-first traversal of the
substitution graph from the observed inputs instead of materialising all
``X^ℓ`` vertices.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import (
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

SequenceT = Tuple[str, ...]

ObservedLike = Union[
    Mapping[Sequence[str], str],
    Iterable[Tuple[Sequence[str], str]],
]


@dataclass(frozen=True)
class QueryCoverage:
    """Coverage strength of one query relative to an observed set."""

    query: SequenceT
    k_cutoff: int
    covered: bool
    covered_at_k_max: bool


@dataclass(frozen=True)
class CoverageEvidence:
    """One functionally k-equivalent subsequence pair and its witnesses."""

    subset_indices: Tuple[int, ...]
    subsequence_a: SequenceT
    subsequence_b: SequenceT
    shared_complements: Tuple[SequenceT, ...]
    matching_count: int
    witness_pairs: Tuple[Tuple[SequenceT, SequenceT], ...]


def _validate_observed(observed: ObservedLike) -> Dict[SequenceT, str]:
    items = observed.items() if isinstance(observed, Mapping) else observed
    table: Dict[SequenceT, str] = {}
    for item in items:
        try:
            inputs, output = item
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "observed must be a mapping or an iterable of (inputs, output) pairs"
            ) from exc
        key = tuple(inputs)
        if key in table and table[key] != output:
            raise ValueError(f"conflicting outputs for observed input {key!r}")
        table[key] = output
    return table


def _resolve_length(
    table: Mapping[SequenceT, str],
    sequence_length: Optional[int],
    queries: Sequence[SequenceT] = (),
) -> int:
    lengths = {len(key) for key in table} | {len(query) for query in queries}
    if sequence_length is not None:
        lengths.add(int(sequence_length))
    if not lengths:
        raise ValueError("cannot determine sequence length from empty inputs")
    if len(lengths) != 1:
        raise ValueError(
            f"all sequences must share one length; got lengths {sorted(lengths)}"
        )
    return lengths.pop()


def _subsets(length: int) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    indices = tuple(range(length))
    subsets: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for size in range(1, length):
        for subset in itertools.combinations(indices, size):
            complement = tuple(i for i in indices if i not in subset)
            subsets.append((subset, complement))
    return subsets


def _project(sequence: SequenceT, indices: Tuple[int, ...]) -> SequenceT:
    return tuple(sequence[i] for i in indices)


def _merge(
    a: SequenceT,
    b: SequenceT,
    subset: Tuple[int, ...],
    complement: Tuple[int, ...],
    length: int,
) -> SequenceT:
    merged: List[str] = [""] * length
    for position, index in enumerate(subset):
        merged[index] = a[position]
    for position, index in enumerate(complement):
        merged[index] = b[position]
    return tuple(merged)


def _build_behaviors(
    table: Mapping[SequenceT, str], length: int
) -> Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Dict[SequenceT, Dict[SequenceT, str]]]:
    behaviors: Dict[
        Tuple[Tuple[int, ...], Tuple[int, ...]],
        Dict[SequenceT, Dict[SequenceT, str]],
    ] = {}
    for subset, complement in _subsets(length):
        bmap: Dict[SequenceT, Dict[SequenceT, str]] = {}
        for sequence, output in table.items():
            a = _project(sequence, subset)
            b = _project(sequence, complement)
            bmap.setdefault(a, {})[b] = output
        behaviors[(subset, complement)] = bmap
    return behaviors


def _equivalence_neighbors(
    behaviors: Mapping[
        Tuple[Tuple[int, ...], Tuple[int, ...]],
        Mapping[SequenceT, Mapping[SequenceT, str]],
    ],
    k: int,
) -> Dict[
    Tuple[Tuple[int, ...], Tuple[int, ...]],
    Dict[SequenceT, List[SequenceT]],
]:
    neighbors: Dict[
        Tuple[Tuple[int, ...], Tuple[int, ...]],
        Dict[SequenceT, List[SequenceT]],
    ] = {}
    for key, bmap in behaviors.items():
        per_subset: Dict[SequenceT, List[SequenceT]] = {}
        items = list(bmap.items())
        for i in range(len(items)):
            a, ctx_a = items[i]
            for j in range(i + 1, len(items)):
                a2, ctx_a2 = items[j]
                shared = ctx_a.keys() & ctx_a2.keys()
                if len(shared) < k:
                    continue
                if all(ctx_a[b] == ctx_a2[b] for b in shared):
                    per_subset.setdefault(a, []).append(a2)
                    per_subset.setdefault(a2, []).append(a)
        neighbors[key] = per_subset
    return neighbors


def _coverage_from_table(
    table: Mapping[SequenceT, str], k: int, length: int
) -> FrozenSet[SequenceT]:
    behaviors = _build_behaviors(table, length)
    neighbors = _equivalence_neighbors(behaviors, k)
    covered = set(table.keys())
    stack = list(table.keys())
    while stack:
        sequence = stack.pop()
        for (subset, complement), per_subset in neighbors.items():
            if not per_subset:
                continue
            a = _project(sequence, subset)
            equivalent = per_subset.get(a)
            if not equivalent:
                continue
            b = _project(sequence, complement)
            for a2 in equivalent:
                candidate = _merge(a2, b, subset, complement, length)
                if candidate not in covered:
                    covered.add(candidate)
                    stack.append(candidate)
    return frozenset(covered)


def compute_coverage(
    observed: ObservedLike,
    k: int,
    sequence_length: Optional[int] = None,
) -> FrozenSet[SequenceT]:
    """Return the k-coverage of ``observed`` for evidence threshold ``k``.

    The k-coverage is the set of all input sequences connected to at least one
    observed input in the substitution graph built with functional
    k-equivalence evidence from ``observed``.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be an integer >= 1")
    table = _validate_observed(observed)
    if not table:
        return frozenset()
    length = _resolve_length(table, sequence_length)
    return _coverage_from_table(table, k, length)


def compute_coverage_evidence(
    observed: ObservedLike,
    k: int,
    sequence_length: Optional[int] = None,
) -> Tuple[CoverageEvidence, ...]:
    """Return evidence for every functionally k-equivalent subsequence pair.

    Each record gives the index subset, canonical subsequence pair
    (``subsequence_a <= subsequence_b``), shared complement contexts whose
    outputs agree, match count, and the full observed sequence witness pairs
    realizing those contexts. Records are ordered canonically.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be an integer >= 1")
    table = _validate_observed(observed)
    if not table:
        return ()
    length = _resolve_length(table, sequence_length)
    behaviors = _build_behaviors(table, length)

    records: List[CoverageEvidence] = []
    for (subset, complement), bmap in behaviors.items():
        subsequences = sorted(bmap.keys())
        for i, subsequence_a in enumerate(subsequences):
            ctx_a = bmap[subsequence_a]
            for subsequence_b in subsequences[i + 1 :]:
                ctx_b = bmap[subsequence_b]
                shared = ctx_a.keys() & ctx_b.keys()
                if len(shared) < k:
                    continue
                if any(ctx_a[context] != ctx_b[context] for context in shared):
                    continue
                complements = tuple(sorted(shared))
                witness_pairs = tuple(
                    (
                        _merge(subsequence_a, context, subset, complement, length),
                        _merge(subsequence_b, context, subset, complement, length),
                    )
                    for context in complements
                )
                records.append(
                    CoverageEvidence(
                        subset_indices=subset,
                        subsequence_a=subsequence_a,
                        subsequence_b=subsequence_b,
                        shared_complements=complements,
                        matching_count=len(complements),
                        witness_pairs=witness_pairs,
                    )
                )
    records.sort(
        key=lambda record: (
            record.subset_indices,
            record.subsequence_a,
            record.subsequence_b,
        )
    )
    return tuple(records)


def compute_cutoffs(
    observed: ObservedLike,
    queries: Sequence[Sequence[str]],
    max_k: int = 8,
    sequence_length: Optional[int] = None,
) -> List[QueryCoverage]:
    """Compute each query's k-cutoff relative to ``observed``.

    The k-cutoff is the largest ``k`` in ``[1, max_k]`` for which the query
    lies in the k-coverage of ``observed`` (0 when outside 1-coverage).
    ``covered_at_k_max`` is true when the query is still covered at ``max_k``
    (the cutoff is saturated at the evaluation cap).
    """
    if isinstance(max_k, bool) or not isinstance(max_k, int) or max_k < 1:
        raise ValueError("max_k must be an integer >= 1")
    table = _validate_observed(observed)
    query_list = [tuple(query) for query in queries]
    if not query_list:
        return []
    length = _resolve_length(table, sequence_length, query_list)
    if not table:
        return [
            QueryCoverage(
                query=query, k_cutoff=0, covered=False, covered_at_k_max=False
            )
            for query in query_list
        ]

    cutoffs = [0] * len(query_list)
    covered_at_max = [False] * len(query_list)
    for k in range(1, max_k + 1):
        coverage = _coverage_from_table(table, k, length)
        for index, query in enumerate(query_list):
            if query in coverage:
                cutoffs[index] = k
                if k == max_k:
                    covered_at_max[index] = True
    return [
        QueryCoverage(
            query=query,
            k_cutoff=cutoffs[index],
            covered=cutoffs[index] >= 1,
            covered_at_k_max=covered_at_max[index],
        )
        for index, query in enumerate(query_list)
    ]
