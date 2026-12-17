"""Training and evaluation steps for the GrokkedTransformer composition task."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from compgen.losses import combined_loss
from compgen.training import to_device


@dataclass
class BatchOutput:
    total_loss: torch.Tensor
    task_loss: torch.Tensor
    contrastive_loss: torch.Tensor
    average_positives: torch.Tensor
    logits: torch.Tensor
    token_accuracy: torch.Tensor


def _autocast_context(device: torch.device, fp16: bool):
    if fp16 and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token argmax accuracy over non-ignored shifted labels."""
    if labels.shape[1] <= 1:
        return logits.new_zeros(())
    pred = logits[:, :-1, :].argmax(dim=-1)
    target = labels[:, 1:]
    mask = target != -100
    correct = ((pred == target) & mask).sum()
    total = mask.sum().clamp_min(1)
    return correct.float() / total.float()


def teacher_exact_match_batch(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Fraction of examples whose entire non-ignored continuation is correct."""
    if labels.shape[1] <= 1:
        return logits.new_zeros(())
    pred = logits[:, :-1, :].argmax(dim=-1)
    target = labels[:, 1:]
    mask = target != -100
    all_ok = ((pred == target) | ~mask).all(dim=1)
    return all_ok.float().mean()


def extract_attention_representation(
    last_attention: torch.Tensor,
    lengths: torch.Tensor,
    representation: str,
) -> torch.Tensor:
    """Extract per-example contrastive features from final-layer attention.

    ``last_attention`` is ``(B, H, L, L)``.  The response token per example is
    its last non-pad token at index ``lengths - 1``.

    - ``matrix``: full flattened attention ``(B, H * L * L)``;
    - ``row``: response token's attention row over key positions
      ``(B, H * L)``;
    - ``code``: response token's attention to itself across heads ``(B, H)``.
    """
    if last_attention is None:
        raise ValueError(
            "The selected attention architecture does not return attention weights"
        )
    if representation not in ("matrix", "row", "code"):
        raise ValueError(f"Unknown contrastive representation: {representation!r}")
    batch, heads, width, _ = last_attention.shape
    if representation == "matrix":
        return last_attention.reshape(batch, -1)

    lengths = lengths.to(device=last_attention.device, dtype=torch.long)
    final_index = (lengths.clamp(min=1, max=width) - 1)
    row_index = final_index.view(batch, 1, 1, 1).expand(batch, heads, 1, width)
    rows = last_attention.gather(2, row_index).squeeze(2)  # (B, H, L)
    if representation == "row":
        return rows.reshape(batch, heads * width)
    self_index = final_index.view(batch, 1, 1).expand(batch, heads, 1)
    return rows.gather(2, self_index).squeeze(2)  # (B, H)


def forward_batch(
    model: torch.nn.Module,
    batch: dict,
    lambda_contrastive: float = 0.0,
    temperature: float = 1.0,
    representation: str = "code",
    match_position: bool = False,
) -> BatchOutput:
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    if lambda_contrastive > 0:
        logits, task_loss, attentions = model(
            input_ids, labels=labels, return_attention=True
        )
        codes = extract_attention_representation(
            attentions[-1], batch["lengths"], representation
        )
    else:
        logits, task_loss = model(input_ids, labels=labels)
        codes = None

    total, task, contrastive, positives = combined_loss(
        task_loss,
        batch["term_ids"],
        representations=codes,
        lambda_contrastive=lambda_contrastive,
        temperature=temperature,
        match_position=match_position,
    )
    return BatchOutput(
        total_loss=total,
        task_loss=task,
        contrastive_loss=contrastive,
        average_positives=positives,
        logits=logits,
        token_accuracy=token_accuracy(logits, labels),
    )


def _greedy_generate_group(
    model: torch.nn.Module,
    prefixes: Sequence[Sequence[int]],
    pad_id: int,
    eos_id: int,
    block_size: int,
    device: torch.device,
    fp16: bool,
) -> List[List[int]]:
    """Greedy-decode continuations for prefixes of the same length."""
    batch = len(prefixes)
    prefix_len = len(prefixes[0]) if prefixes else 0
    ids = torch.tensor(list(prefixes), dtype=torch.long, device=device)
    generated: List[List[int]] = [[] for _ in range(batch)]
    finished = [False] * batch
    max_new = max(block_size - prefix_len, 0)
    for _ in range(max_new):
        with torch.no_grad(), _autocast_context(device, fp16):
            logits = model(ids)
        next_tokens = logits[:, -1, :].argmax(dim=-1).tolist()
        all_done = True
        for row, token_id in enumerate(next_tokens):
            if not finished[row]:
                generated[row].append(int(token_id))
                if int(token_id) == eos_id:
                    finished[row] = True
            if not finished[row]:
                all_done = False
        if all_done:
            break
        ids = torch.cat(
            [ids, torch.tensor(next_tokens, dtype=torch.long, device=device)[:, None]],
            dim=1,
        )
    return generated


def greedy_generate_examples(
    model: torch.nn.Module,
    dataset,
    examples: Sequence[dict],
    device: torch.device,
    block_size: int,
    fp16: bool = False,
    batch_size: int = 512,
) -> List[dict]:
    """Greedy-decode answer continuations for raw dataset examples."""
    eos_id = dataset.token_to_id["</a>"]
    results: List[Optional[dict]] = [None] * len(examples)
    groups: dict = {}
    for idx, example in enumerate(examples):
        prefix_ids = dataset.encode_text(example["input_text"])
        groups.setdefault(len(prefix_ids), []).append((idx, example, prefix_ids))

    for prefix_len, group in groups.items():
        for start in range(0, len(group), batch_size):
            chunk = group[start:start + batch_size]
            generated = _greedy_generate_group(
                model,
                [prefix_ids for _, _, prefix_ids in chunk],
                dataset.pad_id,
                eos_id,
                block_size,
                device,
                fp16,
            )
            for (idx, example, _), token_ids in zip(chunk, generated):
                prediction = "".join(dataset.decode_ids(token_ids))
                expected = example["target_text"][len(example["input_text"]):]
                results[idx] = {
                    "input_text": example["input_text"],
                    "target_text": example["target_text"],
                    "prediction": prediction,
                    "type": example.get("type", "unknown"),
                    "correct": prediction == expected,
                }
    return [item for item in results if item is not None]


def greedy_exact_match_batch(
    model: torch.nn.Module,
    batch: dict,
    dataset,
    block_size: int,
    device: torch.device,
    fp16: bool = False,
) -> float:
    examples = [
        {
            "input_text": input_text,
            "target_text": target_text,
            "type": probe_type,
        }
        for input_text, target_text, probe_type in zip(
            batch["input_text"], batch["target_text"], batch["types"]
        )
    ]
    predictions = greedy_generate_examples(
        model, dataset, examples, device, block_size, fp16
    )
    return float(sum(item["correct"] for item in predictions) / max(len(predictions), 1))


def make_step_fn(variant, config, device):
    device = torch.device(device)
    match_position = variant.positive_match == "same_position"

    def step_fn(model: torch.nn.Module, batch: dict) -> Tuple[torch.Tensor, dict]:
        batch = to_device(batch, device)
        if config.relation_mean_shift:
            model.apply_relation_mean_shift()
        with _autocast_context(device, config.fp16):
            output = forward_batch(
                model,
                batch,
                lambda_contrastive=variant.lambda_contrastive,
                temperature=variant.temperature,
                representation=variant.contrastive_representation,
                match_position=match_position,
            )
        metrics = {
            "task_loss": float(output.task_loss.detach()),
            "contrastive_loss": float(output.contrastive_loss.detach()),
            "avg_positive_partners": float(output.average_positives.detach()),
            "token_accuracy": float(output.token_accuracy.detach()),
        }
        return output.total_loss, metrics

    return step_fn


def make_eval_step_fn(dataset, config, device, greedy: bool = True):
    device = torch.device(device)

    def eval_step(model: torch.nn.Module, batch: dict) -> Tuple[torch.Tensor, dict]:
        batch = to_device(batch, device)
        with _autocast_context(device, config.fp16):
            logits, loss = model(batch["input_ids"], labels=batch["labels"])
        token_acc = token_accuracy(logits, batch["labels"])
        teacher_exact = teacher_exact_match_batch(logits, batch["labels"])
        if greedy:
            accuracy = greedy_exact_match_batch(
                model, batch, dataset, config.block_size, device, config.fp16
            )
        else:
            accuracy = float(teacher_exact.detach())
        metrics = {
            "accuracy": accuracy,
            "teacher_exact_match": float(teacher_exact.detach()),
            "token_accuracy": float(token_acc.detach()),
        }
        return loss, metrics

    return eval_step
