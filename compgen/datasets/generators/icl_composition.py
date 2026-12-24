"""Torch-free generator for the ICL compositional task structures.

Implements the four controlled compositional task structures from the
coverage-principle paper (Chang et al., arXiv:2505.20278, ICLR 2026) as
in-context-learning tasks:

* ``TWO_HOP``: ``b = f1(x1, x2)``, ``t = f2(b, x3)`` (3 inputs).
* ``PARALLEL_TWO_HOP``: ``b1 = f1(x1, x2)``, ``b2 = f2(x3, x4)``,
  ``t = f3(b1, b2)`` (4 inputs).
* ``THREE_HOP``: ``b1 = f1(x1, x2)``, ``b2 = f2(b1, x3)``,
  ``t = f3(b2, x4)`` (4 inputs).
* ``NON_TREE``: ``b = f1(x1, x2)``, ``t = f2(b, x2, x3)`` (3 inputs;
  ``x2`` reaches the output through two paths — path ambiguity).

Each primitive function is a random mapping over the token set; a seeded
fraction (``seen_ratio``, default 0.7) of each function's domain is marked
"seen".  The generator produces a demonstration pool whose primitive
applications all use seen-domain inputs, an in-context in-distribution (ID)
test set of unseen in-domain combinations, and an out-of-coverage test set
with at least one unseen primitive application.

A record carries the input tokens, final output token, intermediate token(s)
in composition order (for chain-of-thought formatting), and its split label.
The module imports no torch (standard library only) and uses a local
``random.Random(seed)`` so a fixed config and seed always produce identical
tasks, splits, and records.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

META_KEY = "__meta__"

# Single-character tokens keep prompts tokenizer-friendly (the paper's
# ``<t_0>`` markers are multi-token additions to a GPT-2 vocabulary).
DEFAULT_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

# A wiring argument is ``("input", index)`` (a task input token) or
# ``("state", primitive_name)`` (the output of a previous primitive step).
_WiringArg = Tuple[str, object]
_Wiring = Tuple[Tuple[str, Tuple[_WiringArg, ...]], ...]


class ICLTaskStructure(Enum):
    """The four controlled compositional task structures."""

    TWO_HOP = "two_hop"
    PARALLEL_TWO_HOP = "parallel_two_hop"
    THREE_HOP = "three_hop"
    NON_TREE = "non_tree"

    @property
    def wiring(self) -> _Wiring:
        """Ordered primitive applications: ``(primitive_name, arguments)``."""
        return WIRING[self]

    @property
    def num_inputs(self) -> int:
        indices = [
            int(arg[1])
            for _, args in self.wiring
            for arg in args
            if arg[0] == "input"
        ]
        return max(indices) + 1

    @property
    def primitive_arities(self) -> Dict[str, int]:
        return {name: len(args) for name, args in self.wiring}

    @property
    def intermediate_names(self) -> Tuple[str, ...]:
        """Names of the primitive outputs before the final output, in order."""
        return tuple(name for name, _ in self.wiring[:-1])


WIRING: Dict[ICLTaskStructure, _Wiring] = {
    ICLTaskStructure.TWO_HOP: (
        ("f1", (("input", 0), ("input", 1))),
        ("f2", (("state", "f1"), ("input", 2))),
    ),
    ICLTaskStructure.PARALLEL_TWO_HOP: (
        ("f1", (("input", 0), ("input", 1))),
        ("f2", (("input", 2), ("input", 3))),
        ("f3", (("state", "f1"), ("state", "f2"))),
    ),
    ICLTaskStructure.THREE_HOP: (
        ("f1", (("input", 0), ("input", 1))),
        ("f2", (("state", "f1"), ("input", 2))),
        ("f3", (("state", "f2"), ("input", 3))),
    ),
    ICLTaskStructure.NON_TREE: (
        ("f1", (("input", 0), ("input", 1))),
        # x2 (index 1) feeds f1 above and f2 directly here (path ambiguity).
        ("f2", (("state", "f1"), ("input", 1), ("input", 2))),
    ),
}


def default_alphabet(token_set_size: int) -> Tuple[str, ...]:
    """Return the default single-character token alphabet for ``token_set_size``."""
    if token_set_size < 2:
        raise ValueError("token_set_size must be at least 2")
    if token_set_size > len(DEFAULT_ALPHABET):
        raise ValueError(
            f"token_set_size={token_set_size} exceeds the default alphabet length "
            f"({len(DEFAULT_ALPHABET)}); pass token_alphabet explicitly"
        )
    return tuple(DEFAULT_ALPHABET[:token_set_size])


@dataclass(frozen=True)
class ICLTaskConfig:
    """Configuration for generating one ICL compositional task instance."""

    structure: ICLTaskStructure = ICLTaskStructure.TWO_HOP
    token_set_size: int = 8
    seen_ratio: float = 0.7
    demo_pool_size: int = 64
    id_test_size: int = 32
    ood_test_size: int = 32
    token_alphabet: Optional[str] = None
    seed: int = 42
    max_enumeration: int = 2_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.structure, ICLTaskStructure):
            raise TypeError(
                "structure must be an ICLTaskStructure enum member, not "
                f"{type(self.structure).__name__}"
            )
        if (
            isinstance(self.token_set_size, bool)
            or not isinstance(self.token_set_size, int)
            or self.token_set_size < 2
        ):
            raise ValueError("token_set_size must be an integer >= 2")
        if not (0.0 < float(self.seen_ratio) < 1.0):
            raise ValueError("seen_ratio must be in (0, 1)")
        for name in ("demo_pool_size", "id_test_size", "ood_test_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            isinstance(self.max_enumeration, bool)
            or not isinstance(self.max_enumeration, int)
            or self.max_enumeration < 1
        ):
            raise ValueError("max_enumeration must be a positive integer")
        if self.token_alphabet is not None:
            if not isinstance(self.token_alphabet, str):
                raise TypeError("token_alphabet must be a string of characters")
            if len(set(self.token_alphabet)) != len(self.token_alphabet):
                raise ValueError("token_alphabet characters must be unique")
            if len(self.token_alphabet) < self.token_set_size:
                raise ValueError(
                    f"token_alphabet has {len(self.token_alphabet)} characters, "
                    f"fewer than token_set_size={self.token_set_size}"
                )
        else:
            default_alphabet(self.token_set_size)

    @property
    def tokens(self) -> Tuple[str, ...]:
        """The task's token set (single-character tokens, in alphabet order)."""
        if self.token_alphabet is not None:
            return tuple(self.token_alphabet[: self.token_set_size])
        return default_alphabet(self.token_set_size)


@dataclass(frozen=True)
class PrimitiveFunction:
    """A random primitive mapping with its seen-input subset."""

    name: str
    arity: int
    outputs: Mapping[Tuple[str, ...], str]
    seen_inputs: FrozenSet[Tuple[str, ...]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "arity": self.arity,
            "outputs": [
                {"args": list(args), "output": output}
                for args, output in self.outputs.items()
            ],
            "seen_inputs": [list(args) for args in sorted(self.seen_inputs)],
        }


@dataclass(frozen=True)
class ICLRecord:
    """One example of a generated ICL compositional task."""

    structure: str
    inputs: Tuple[str, ...]
    output: str
    intermediates: Tuple[str, ...]
    split: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "structure": self.structure,
            "inputs": list(self.inputs),
            "output": self.output,
            "intermediates": list(self.intermediates),
            "split": self.split,
        }


@dataclass(frozen=True)
class ICLTaskData:
    """A generated task instance and its three ICL splits."""

    config: ICLTaskConfig
    tokens: Tuple[str, ...]
    primitives: Dict[str, PrimitiveFunction]
    demonstration_pool: Tuple[ICLRecord, ...]
    id_test: Tuple[ICLRecord, ...]
    ood_test: Tuple[ICLRecord, ...]

    SPLITS = ("demonstrations", "id_test", "ood_test")

    def task_dict(self) -> Dict[str, object]:
        config = self.config
        return {
            "structure": config.structure.value,
            "tokens": list(self.tokens),
            "primitives": {
                name: primitive.to_dict() for name, primitive in self.primitives.items()
            },
            "config": {
                "structure": config.structure.value,
                "token_set_size": config.token_set_size,
                "seen_ratio": config.seen_ratio,
                "demo_pool_size": config.demo_pool_size,
                "id_test_size": config.id_test_size,
                "ood_test_size": config.ood_test_size,
                "token_alphabet": config.token_alphabet,
                "seed": config.seed,
            },
        }

    def split_records(self) -> Dict[str, Tuple[ICLRecord, ...]]:
        return {
            "demonstrations": self.demonstration_pool,
            "id_test": self.id_test,
            "ood_test": self.ood_test,
        }

    def write(self, output_dir: str) -> Dict[str, Path]:
        """Write ``task.json`` and one JSON Lines file per split.

        Each JSON Lines split starts with a ``{"__meta__": ...}`` header line
        and is followed by one record per line, matching the offline-dataset
        convention.
        """
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        task_path = root / "task.json"
        with task_path.open("w", encoding="utf-8") as stream:
            json.dump(self.task_dict(), stream, indent=2)
        written: Dict[str, Path] = {"task": task_path}
        for split_name, records in self.split_records().items():
            path = root / f"{split_name}.jsonl"
            meta = {
                "structure": self.config.structure.value,
                "split": split_name,
                "counts": {"total": len(records)},
                "config": self.task_dict()["config"],
            }
            with path.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps({META_KEY: meta}) + "\n")
                for record in records:
                    stream.write(json.dumps(record.to_dict()) + "\n")
            written[split_name] = path
        return written


def _argument_value(
    inputs: Sequence[str],
    state: Mapping[str, str],
    arg: _WiringArg,
) -> str:
    kind, value = arg
    if kind == "input":
        return inputs[int(value)]
    return state[str(value)]


def evaluate_task(
    structure: ICLTaskStructure,
    inputs: Sequence[str],
    primitives: Mapping[str, PrimitiveFunction],
) -> Tuple[str, Tuple[str, ...]]:
    """Evaluate the composed primitive functions on ``inputs``.

    Returns ``(final_output, intermediates)`` where ``intermediates`` lists the
    primitive outputs before the final output in composition order.
    """
    if len(inputs) != structure.num_inputs:
        raise ValueError(
            f"{structure.value} expects {structure.num_inputs} inputs, got {len(inputs)}"
        )
    state: Dict[str, str] = {}
    outputs: List[str] = []
    for name, args in structure.wiring:
        values = tuple(_argument_value(inputs, state, arg) for arg in args)
        value = primitives[name].outputs[values]
        state[name] = value
        outputs.append(value)
    return outputs[-1], tuple(outputs[:-1])


def _classify_inputs(
    structure: ICLTaskStructure,
    inputs: Sequence[str],
    primitives: Mapping[str, PrimitiveFunction],
) -> Tuple[bool, str, Tuple[str, ...]]:
    """Return ``(all_primitive_applications_seen, output, intermediates)``."""
    state: Dict[str, str] = {}
    outputs: List[str] = []
    all_seen = True
    for name, args in structure.wiring:
        values = tuple(_argument_value(inputs, state, arg) for arg in args)
        primitive = primitives[name]
        if values not in primitive.seen_inputs:
            all_seen = False
        value = primitive.outputs[values]
        state[name] = value
        outputs.append(value)
    return all_seen, outputs[-1], tuple(outputs[:-1])


class ICLCompositionGenerator:
    """Generate a task instance and ICL splits for the coverage-principle tasks."""

    def __init__(self, config: ICLTaskConfig):
        if not isinstance(config, ICLTaskConfig):
            raise TypeError("config must be an ICLTaskConfig")
        self.config = config

    def _build_primitives(self, rng: random.Random) -> Dict[str, PrimitiveFunction]:
        tokens = self.config.tokens
        primitives: Dict[str, PrimitiveFunction] = {}
        for name, arity in self.config.structure.primitive_arities.items():
            domain = list(itertools.product(tokens, repeat=arity))
            outputs = {args: rng.choice(tokens) for args in domain}
            shuffled = list(domain)
            rng.shuffle(shuffled)
            seen_count = int(round(self.config.seen_ratio * len(domain)))
            seen_count = max(1, min(len(domain) - 1, seen_count))
            primitives[name] = PrimitiveFunction(
                name=name,
                arity=arity,
                outputs=outputs,
                seen_inputs=frozenset(shuffled[:seen_count]),
            )
        return primitives

    def _enumerate_candidates(
        self, primitives: Mapping[str, PrimitiveFunction]
    ) -> Tuple[List[tuple], List[tuple]]:
        tokens = self.config.tokens
        num_inputs = self.config.structure.num_inputs
        in_items: List[tuple] = []
        out_items: List[tuple] = []
        for inputs in itertools.product(tokens, repeat=num_inputs):
            in_domain, output, intermediates = _classify_inputs(
                self.config.structure, inputs, primitives
            )
            item = (inputs, output, intermediates)
            if in_domain:
                in_items.append(item)
            else:
                out_items.append(item)
        return in_items, out_items

    def _sample_candidates(
        self,
        primitives: Mapping[str, PrimitiveFunction],
        rng: random.Random,
    ) -> Tuple[List[tuple], List[tuple]]:
        tokens = self.config.tokens
        num_inputs = self.config.structure.num_inputs
        needed_in = self.config.demo_pool_size + self.config.id_test_size
        needed_out = self.config.ood_test_size
        in_items: List[tuple] = []
        out_items: List[tuple] = []
        seen_in = set()
        seen_out = set()
        max_attempts = max(1000, 50 * (needed_in + needed_out))
        attempts = 0
        while (
            len(in_items) < needed_in or len(out_items) < needed_out
        ) and attempts < max_attempts:
            attempts += 1
            inputs = tuple(rng.choice(tokens) for _ in range(num_inputs))
            in_domain, output, intermediates = _classify_inputs(
                self.config.structure, inputs, primitives
            )
            if in_domain:
                if inputs not in seen_in:
                    seen_in.add(inputs)
                    in_items.append((inputs, output, intermediates))
            else:
                if inputs not in seen_out:
                    seen_out.add(inputs)
                    out_items.append((inputs, output, intermediates))
        return in_items, out_items

    def _collect_candidates(
        self,
        primitives: Mapping[str, PrimitiveFunction],
        rng: random.Random,
    ) -> Tuple[List[tuple], List[tuple]]:
        total = len(self.config.tokens) ** self.config.structure.num_inputs
        if total <= self.config.max_enumeration:
            return self._enumerate_candidates(primitives)
        return self._sample_candidates(primitives, rng)

    def _make_record(self, item: tuple, split: str) -> ICLRecord:
        inputs, output, intermediates = item
        return ICLRecord(
            structure=self.config.structure.value,
            inputs=tuple(inputs),
            output=output,
            intermediates=tuple(intermediates),
            split=split,
        )

    def generate(self) -> ICLTaskData:
        cfg = self.config
        rng = random.Random(cfg.seed)
        primitives = self._build_primitives(rng)
        in_items, out_items = self._collect_candidates(primitives, rng)

        needed_in = cfg.demo_pool_size + cfg.id_test_size
        if len(in_items) < needed_in:
            raise ValueError(
                f"only {len(in_items)} in-domain tuples for {cfg.structure.value} "
                f"with token_set_size={cfg.token_set_size}; need "
                f"demo_pool_size + id_test_size = {needed_in}. Increase "
                "token_set_size or lower the split sizes."
            )
        if len(out_items) < cfg.ood_test_size:
            raise ValueError(
                f"only {len(out_items)} out-of-domain tuples for "
                f"{cfg.structure.value}; need ood_test_size={cfg.ood_test_size}. "
                "Increase token_set_size or lower ood_test_size."
            )

        pool_indices = rng.sample(range(len(in_items)), cfg.demo_pool_size)
        pool_index_set = set(pool_indices)
        pool_items = [in_items[i] for i in pool_indices]
        remaining_in = [in_items[i] for i in range(len(in_items)) if i not in pool_index_set]
        id_indices = rng.sample(range(len(remaining_in)), cfg.id_test_size)
        id_items = [remaining_in[i] for i in id_indices]
        ood_indices = rng.sample(range(len(out_items)), cfg.ood_test_size)
        ood_items = [out_items[i] for i in ood_indices]

        return ICLTaskData(
            config=cfg,
            tokens=cfg.tokens,
            primitives=primitives,
            demonstration_pool=tuple(
                self._make_record(item, "demonstrations") for item in pool_items
            ),
            id_test=tuple(self._make_record(item, "id_test") for item in id_items),
            ood_test=tuple(self._make_record(item, "ood_test") for item in ood_items),
        )

    def save(self, output_dir: str) -> Dict[str, Path]:
        return self.generate().write(output_dir)
