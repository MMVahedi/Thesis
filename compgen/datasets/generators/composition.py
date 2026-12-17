"""Torch-free generator for the GrokkedTransformer composition task.

Reproduces the data-generation logic from the reference repository's
``composition.ipynb`` for the default two-hop setting: a random knowledge base
of atomic facts ``(head, relation) -> tail``, two-hop inferred facts
``(head, r1, r2) -> tail``, a held-out OOD atomic split, ID/OOD inferred
splits, and downsampled training-inferred sets controlled by ``phi``.

Inferred facts can also use a configurable number of ``num_hops`` relation
edges (``(head, r1, ..., r_hop) -> tail``); ``num_hops=2`` preserves the
reference two-hop behavior exactly.  The module deliberately imports no torch.

All sampling uses a local ``numpy.random.RandomState(seed)`` so a fixed config
and seed always produce identical records, independent of global random state
or dict/set iteration order.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from compgen.datasets.generators.base import META_KEY

SPECIAL_TOKENS = ("<mask>", "<sep>", "<a>", "</a>", "<q>", "</q>")


@dataclass(frozen=True)
class CompositionConfig:
    """Configuration for one or more composition dataset outputs."""

    num_entities: int = 2000
    num_relations: int = 200
    out_degree: int = 20
    ood_atomic_ratio: float = 0.05
    num_hops: int = 2
    test_size: int = 3000
    # One or several inferred-fact downsampling ratios (relative to the ID
    # atomic fact count), matching the reference notebook's ``phi`` values.
    phi: Tuple[float, ...] = (12.6,)
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.phi, (int, float)):
            object.__setattr__(self, "phi", (float(self.phi),))
        else:
            object.__setattr__(self, "phi", tuple(float(p) for p in self.phi))
        if not self.phi or any(p <= 0 for p in self.phi):
            raise ValueError("phi must contain positive downsampling ratios")
        if self.num_entities <= 0 or self.num_relations <= 0:
            raise ValueError("num_entities and num_relations must be positive")
        if not (0 < self.out_degree <= self.num_relations):
            raise ValueError("out_degree must be in (0, num_relations]")
        if not (0.0 < self.ood_atomic_ratio < 1.0):
            raise ValueError("ood_atomic_ratio must be in (0, 1)")
        if (
            isinstance(self.num_hops, bool)
            or not isinstance(self.num_hops, int)
            or self.num_hops < 2
        ):
            raise ValueError("num_hops must be an integer >= 2")
        if self.test_size < 0:
            raise ValueError("test_size must be non-negative")


def _form_items(value_tokens: Iterable[str], target_token: str) -> dict:
    input_text = "".join(value_tokens)
    target_text = input_text + target_token + "</a>"
    return {"input_text": input_text, "target_text": target_text}


def _choose(records: List[dict], ratio_or_count, rng: np.random.RandomState) -> List[dict]:
    if isinstance(ratio_or_count, float):
        num = round(ratio_or_count * len(records))
    else:
        num = int(ratio_or_count)
    if num >= len(records):
        return records
    if num <= 0:
        return []
    indices = rng.choice(len(records), num, replace=False).tolist()
    return [records[i] for i in indices]


def _build_adjacency(
    facts: Sequence[Tuple[str, str, str]],
) -> Dict[str, List[Tuple[str, str]]]:
    """Group ``(head, relation, tail)`` facts by head, preserving order."""
    adjacency: Dict[str, List[Tuple[str, str]]] = {}
    for head, relation, tail in facts:
        adjacency.setdefault(head, []).append((relation, tail))
    return adjacency


def _sample_walk(
    adjacency: Dict[str, List[Tuple[str, str]]],
    heads: Sequence[str],
    num_hops: int,
    rng: np.random.RandomState,
) -> Optional[Tuple[str, Tuple[str, ...], str]]:
    """Sample one deterministic random walk of exactly ``num_hops`` edges."""
    if not heads:
        return None
    start = heads[int(rng.randint(len(heads)))]
    current = start
    relations: List[str] = []
    for _ in range(num_hops):
        edges = adjacency.get(current)
        if not edges:
            return None
        relation, tail = edges[int(rng.randint(len(edges)))]
        relations.append(relation)
        current = tail
    return start, tuple(relations), current


class CompositionGenerator:
    """Generate train/valid/test JSON Lines datasets for composition."""

    SPLIT_FILES = ("train.jsonl", "valid.jsonl", "test.jsonl")

    def __init__(self, config: CompositionConfig):
        self.config = config

    @staticmethod
    def _split(records: list, ratio: float, rng: np.random.RandomState):
        num = round(ratio * len(records))
        selected = set(rng.choice(len(records), num, replace=False).tolist())
        first, second = [], []
        for index, item in enumerate(records):
            (first if index in selected else second).append(item)
        return first, second

    def _sample_multihop_inferred(
        self,
        id_atomics: Sequence[Tuple[str, str, str]],
        ood_atomics: Sequence[Tuple[str, str, str]],
        rng: np.random.RandomState,
    ) -> Tuple[List[dict], List[dict], List[dict]]:
        """Sample deterministic ID and OOD inferred chains for ``num_hops > 2``.

        Random walks are restricted to the ID-only or OOD-only adjacency
        subgraph so every sampled chain has all supporting facts on one side of
        the split, matching the reference two-hop classification.  The number of
        attempts is bounded by the requested output counts rather than the full
        ``out_degree ** num_hops`` chain space.
        """
        cfg = self.config
        id_adj = _build_adjacency(id_atomics)
        ood_adj = _build_adjacency(ood_atomics)
        id_heads = list(id_adj.keys())
        ood_heads = list(ood_adj.keys())

        max_train_target = max(
            round(phi * len(id_atomics)) for phi in cfg.phi
        )
        iid_target = cfg.test_size
        id_needed = max(
            math.ceil(max_train_target / 0.995) if max_train_target > 0 else 0,
            math.ceil(iid_target / 0.005) if iid_target > 0 else 0,
            1,
        )
        id_max_attempts = max(id_needed * 4, 2000)
        id_stall_limit = max(2000, min(id_needed, 20000))

        train_inferred: List[dict] = []
        test_inferred_iid: List[dict] = []
        seen_id = set()
        attempts = 0
        stalled = 0
        while (
            attempts < id_max_attempts
            and stalled < id_stall_limit
            and (
                len(train_inferred) < max_train_target
                or len(test_inferred_iid) < iid_target
            )
        ):
            attempts += 1
            walk = _sample_walk(id_adj, id_heads, cfg.num_hops, rng)
            if walk is None:
                stalled += 1
                continue
            head, relations, tail = walk
            key = (head, *relations, tail)
            if key in seen_id:
                stalled += 1
                continue
            seen_id.add(key)
            stalled = 0
            record = _form_items((head, *relations), tail)
            if rng.uniform() > 0.005:
                train_inferred.append(record)
            else:
                test_inferred_iid.append(record)

        test_inferred_ood: List[dict] = []
        ood_target = cfg.test_size
        if ood_target > 0 and ood_heads:
            ood_max_attempts = max(ood_target * 32, 2000)
            ood_stall_limit = max(2000, min(ood_target * 2, 10000))
            seen_ood = set()
            attempts = 0
            stalled = 0
            while (
                attempts < ood_max_attempts
                and stalled < ood_stall_limit
                and len(test_inferred_ood) < ood_target
            ):
                attempts += 1
                walk = _sample_walk(ood_adj, ood_heads, cfg.num_hops, rng)
                if walk is None:
                    stalled += 1
                    continue
                head, relations, tail = walk
                key = (head, *relations, tail)
                if key in seen_ood:
                    stalled += 1
                    continue
                seen_ood.add(key)
                stalled = 0
                test_inferred_ood.append(
                    _form_items((head, *relations), tail)
                )

        return train_inferred, test_inferred_iid, test_inferred_ood

    def generate(self) -> Dict[str, Dict[str, object]]:
        """Return ``{phi_string: {"train", "valid", "test", "vocab", ...}}``."""
        cfg = self.config
        rng = np.random.RandomState(cfg.seed)

        entities = [f"<e_{i}>" for i in range(cfg.num_entities)]
        relations = [f"<r_{j}>" for j in range(cfg.num_relations)]

        atomic_dict: Dict[str, List[Tuple[str, str]]] = {}
        atomics: List[Tuple[str, str, str]] = []
        for entity in entities:
            selected_rows = rng.choice(
                cfg.num_relations, size=cfg.out_degree, replace=False
            ).tolist()
            for row_idx in selected_rows:
                col_idx = int(rng.randint(cfg.num_entities))
                head = entity
                relation = relations[row_idx]
                tail = entities[col_idx]
                atomics.append((head, relation, tail))
                atomic_dict.setdefault(head, []).append((relation, tail))

        # Reference splits 5% of atomics into the OOD set (first return value).
        ood_atomics, id_atomics = self._split(
            atomics, cfg.ood_atomic_ratio, rng
        )
        ood_set = set(ood_atomics)

        id_atomic_facts = [_form_items((h, r), t) for (h, r, t) in id_atomics]
        ood_atomic_facts = [_form_items((h, r), t) for (h, r, t) in ood_atomics]

        if cfg.num_hops == 2:
            train_inferred: List[dict] = []
            test_inferred_iid: List[dict] = []
            test_inferred_ood: List[dict] = []
            for entity in entities:
                for r1, middle in atomic_dict.get(entity, []):
                    for r2, tail in atomic_dict.get(middle, []):
                        first_ood = (entity, r1, middle) in ood_set
                        second_ood = (middle, r2, tail) in ood_set
                        if first_ood or second_ood:
                            if first_ood and second_ood:
                                test_inferred_ood.append(
                                    _form_items((entity, r1, r2), tail)
                                )
                            continue
                        if rng.uniform() > 0.005:
                            train_inferred.append(
                                _form_items((entity, r1, r2), tail)
                            )
                        else:
                            test_inferred_iid.append(
                                _form_items((entity, r1, r2), tail)
                            )
        else:
            (
                train_inferred,
                test_inferred_iid,
                test_inferred_ood,
            ) = self._sample_multihop_inferred(id_atomics, ood_atomics, rng)

        vocab = list(entities) + list(relations) + list(SPECIAL_TOKENS)

        # Shared probe samples across all phi outputs, mirroring the notebook.
        id_atomic_probe = _choose(id_atomic_facts, cfg.test_size, rng)
        ood_atomic_probe = _choose(ood_atomic_facts, cfg.test_size, rng)
        iid_probe = _choose(test_inferred_iid, cfg.test_size, rng)
        ood_probe = _choose(test_inferred_ood, cfg.test_size, rng)

        # Keep the atomic identity alongside each record for deterministic typing.
        all_atomics = []
        all_atomics.extend(
            {**item, "type": "id_atomic"} for item in id_atomic_facts
        )
        all_atomics.extend(
            {**item, "type": "ood_atomic"} for item in ood_atomic_facts
        )

        outputs: Dict[str, Dict[str, object]] = {}
        for phi in cfg.phi:
            phi_key = str(float(phi))
            train_inferred_ds = _choose(
                train_inferred, round(phi * len(id_atomic_facts)), rng
            )
            train = (
                [deepcopy(item) for item in all_atomics]
                + [{**deepcopy(item), "type": "train_inferred"} for item in train_inferred_ds]
            )
            valid = [
                {**deepcopy(item), "type": "test_inferred_ood"}
                for item in ood_probe
            ]

            probes: List[dict] = []
            for item in id_atomic_probe:
                copied = deepcopy(item)
                copied["type"] = "id_atomic"
                probes.append(copied)
            for item in ood_atomic_probe:
                copied = deepcopy(item)
                copied["type"] = "ood_atomic"
                probes.append(copied)
            for item in _choose(train_inferred_ds, cfg.test_size, rng):
                copied = deepcopy(item)
                copied["type"] = "train_inferred"
                probes.append(copied)
            for item in iid_probe:
                copied = deepcopy(item)
                copied["type"] = "test_inferred_iid"
                probes.append(copied)
            for item in ood_probe:
                copied = deepcopy(item)
                copied["type"] = "test_inferred_ood"
                probes.append(copied)

            outputs[phi_key] = {
                "train": train,
                "valid": valid,
                "test": probes,
                "vocab": list(vocab),
                "counts": {
                    "id_atomic": len(id_atomic_facts),
                    "ood_atomic": len(ood_atomic_facts),
                    "train_inferred": len(train_inferred_ds),
                    "valid": len(valid),
                    "test": len(probes),
                },
            }
        return outputs

    @staticmethod
    def dataset_dir_name(config: CompositionConfig, phi: float) -> str:
        name = f"composition.{config.num_entities}.{config.num_relations}.{float(phi)}"
        if config.num_hops != 2:
            name += f".hop{config.num_hops}"
        return name

    def save(self, output_dir: str) -> Dict[str, Path]:
        """Write every configured phi dataset under ``output_dir``.

        Each phi gets a ``composition.<entities>.<relations>.<phi>`` subdirectory
        (with a ``.hop<num_hops>`` suffix when ``num_hops != 2``) containing
        ``train.jsonl``, ``valid.jsonl``, ``test.jsonl`` (with a metadata header
        line) and ``vocab.json``.
        """
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        generated = self.generate()
        written: Dict[str, Path] = {}
        for phi in self.config.phi:
            phi_key = str(float(phi))
            dataset_dir = root / self.dataset_dir_name(self.config, phi)
            dataset_dir.mkdir(parents=True, exist_ok=True)
            data = generated[phi_key]
            for split in ("train", "valid", "test"):
                path = dataset_dir / f"{split}.jsonl"
                with path.open("w", encoding="utf-8") as stream:
                    meta = {
                        "config": asdict(self.config),
                        "phi": float(phi),
                        "split": split,
                        "counts": data["counts"],
                    }
                    stream.write(json.dumps({META_KEY: meta}) + "\n")
                    for record in data[split]:
                        stream.write(json.dumps(record) + "\n")
            vocab_path = dataset_dir / "vocab.json"
            with vocab_path.open("w", encoding="utf-8") as stream:
                json.dump(data["vocab"], stream)
            written[phi_key] = dataset_dir
        return written
