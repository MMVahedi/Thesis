"""Torch-facing reader for the GrokkedTransformer composition datasets.

Reads only the JSON Lines files and ``vocab.json`` written by
``compgen.datasets.generators.composition`` — no fact-generation logic lives
here.  Dataset texts are concatenations of atomic special tokens (``<e_i>``,
``<r_j>``, ``</a>``, ...), so tokenization is an explicit lookup into the
generated vocabulary rather than BPE.

Vocabulary layout mirrors the reference setup where the GPT-2 base vocabulary
is reserved before the dataset tokens are added:

- ``pad_id`` is ``reserved_base_vocab_size - 1`` when a base vocabulary is
  reserved (the GPT-2 EOS slot, id 50256), otherwise 0;
- dataset tokens start at ``reserved_base_vocab_size`` when a base vocabulary is
  reserved, otherwise at 1 (leaving id 0 as padding);
- ``vocab_size`` is padded up to a multiple of ``vocab_padding_multiple``
  (default 8, matching the reference ``resize_token_embeddings`` call).

Labels mask the input prefix and padding positions with ``-100`` so the causal
loss is computed only on the answer continuation.  Each example also carries
ontology-token term identifiers for the shared-term contrastive loss.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from compgen.datasets.generators.base import META_KEY

_TOKEN_PATTERN = re.compile(r"<[^>]+>")
_SPECIAL_TOKENS = {"<mask>", "<sep>", "<a>", "</a>", "<q>", "</q>"}


def _tokenize_text(text: str) -> List[str]:
    tokens = _TOKEN_PATTERN.findall(text)
    if "".join(tokens) != text:
        raise ValueError(f"Text is not a concatenation of atomic tokens: {text!r}")
    return tokens


class CompositionDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        vocab_path: Optional[str] = None,
        reserved_base_vocab_size: int = 50257,
        vocab_padding_multiple: int = 8,
        ignore_index: int = -100,
    ):
        if reserved_base_vocab_size < 0:
            raise ValueError("reserved_base_vocab_size must be non-negative")
        if vocab_padding_multiple < 1:
            raise ValueError("vocab_padding_multiple must be >= 1")
        self.jsonl_path = Path(jsonl_path)
        self.ignore_index = ignore_index
        self.reserved_base_vocab_size = reserved_base_vocab_size
        self.vocab_padding_multiple = vocab_padding_multiple

        if vocab_path is None:
            vocab_path = self.jsonl_path.parent / "vocab.json"
        self.vocab_path = Path(vocab_path)
        with self.vocab_path.open(encoding="utf-8") as stream:
            self.vocab: List[str] = json.load(stream)

        if reserved_base_vocab_size > 0:
            self.pad_id = reserved_base_vocab_size - 1
            first_token_id = reserved_base_vocab_size
        else:
            self.pad_id = 0
            first_token_id = 1
        self.token_to_id: Dict[str, int] = {
            token: first_token_id + index for index, token in enumerate(self.vocab)
        }
        self.id_to_token: Dict[int, str] = {
            token_id: token for token, token_id in self.token_to_id.items()
        }
        raw_vocab_size = first_token_id + len(self.vocab)
        multiple = vocab_padding_multiple
        self.vocab_size = ((raw_vocab_size + multiple - 1) // multiple) * multiple
        self.special_tokens = _SPECIAL_TOKENS

        self.meta: dict = {}
        self.examples: List[dict] = []
        with self.jsonl_path.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if META_KEY in record:
                    self.meta = record[META_KEY]
                else:
                    self.examples.append(record)

    def __len__(self) -> int:
        return len(self.examples)

    def tokenize(self, text: str) -> List[str]:
        return _tokenize_text(text)

    def encode_text(self, text: str) -> List[int]:
        return [self.token_to_id[token] for token in self.tokenize(text)]

    def decode_ids(self, ids) -> List[str]:
        return [self.id_to_token.get(int(token_id), "<unk>") for token_id in ids]

    def _term_ids(self, target_ids: List[int], target_tokens: List[str]) -> List[int]:
        # Ontology tokens only; punctuation tokens are excluded.
        return [
            token_id
            for token_id, token in zip(target_ids, target_tokens)
            if token not in self.special_tokens
        ]

    def __getitem__(self, idx: int) -> dict:
        record = self.examples[idx]
        input_text = record["input_text"]
        target_text = record["target_text"]
        target_tokens = self.tokenize(target_text)
        prefix_tokens = self.tokenize(input_text)
        if target_tokens[: len(prefix_tokens)] != prefix_tokens:
            raise ValueError(
                f"Record {idx}: input_text is not a prefix of target_text"
            )
        target_ids = [self.token_to_id[token] for token in target_tokens]
        labels = list(target_ids)
        prefix_length = len(prefix_tokens)
        labels[:prefix_length] = [self.ignore_index] * prefix_length
        term_ids = self._term_ids(target_ids, target_tokens)
        return {
            "input_ids": torch.tensor(target_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "length": torch.tensor(len(target_ids), dtype=torch.long),
            "prefix_length": torch.tensor(prefix_length, dtype=torch.long),
            "term_ids": torch.tensor(term_ids, dtype=torch.long),
            "type": record.get("type", "unknown"),
            "input_text": input_text,
            "target_text": target_text,
        }


def make_composition_collate_fn(
    pad_id: int,
    max_length: Optional[int] = None,
    ignore_index: int = -100,
):
    """Build a collate_fn padding to ``max_length`` or the batch maximum."""

    def collate(batch: List[dict]) -> dict:
        lengths = [int(item["length"]) for item in batch]
        width = max(lengths) if max_length is None else int(max_length)
        max_terms = max(int(item["term_ids"].numel()) for item in batch)

        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), ignore_index, dtype=torch.long)
        term_ids = torch.empty((len(batch), max_terms), dtype=torch.long)
        out_lengths = torch.empty(len(batch), dtype=torch.long)
        prefix_lengths = torch.empty(len(batch), dtype=torch.long)

        for row, item in enumerate(batch):
            length = min(int(item["length"]), width)
            out_lengths[row] = length
            prefix_lengths[row] = int(item["prefix_length"])
            input_ids[row, :length] = item["input_ids"][:length]
            labels[row, :length] = item["labels"][:length]
            n_terms = int(item["term_ids"].numel())
            term_ids[row, :n_terms] = item["term_ids"]
            if n_terms < max_terms:
                # Unique negative padding per example/column so padding never
                # creates accidental positive pairs in the contrastive loss.
                term_ids[row, n_terms:] = -(row * max_terms + n_terms + 1)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "lengths": out_lengths,
            "prefix_lengths": prefix_lengths,
            "term_ids": term_ids,
            "types": [item["type"] for item in batch],
            "input_text": [item["input_text"] for item in batch],
            "target_text": [item["target_text"] for item in batch],
        }

    return collate
