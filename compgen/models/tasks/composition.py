"""Native PyTorch composition causal decoder for the GrokkedTransformer task.

A GPT-2-style decoder composed from the package's configurable attention
modules: learned token/position embeddings, a stack of pre-LayerNorm decoder
blocks with causal attention, GELU/ReLU feed-forward blocks, a final norm, and
a tied language-model head.  The task model exposes the paper's switches:
LayerNorm can be disabled, the MLP can be disabled/shared, the stack can be run
recurrently (optionally with softmax re-embedding), shared memory MLPs can be
added, and output-head rows for OOD relations can be shifted toward the ID
relation mean/scale.

Causality is enforced by passing an additive upper-triangular ``-inf``
``score_bias`` to the shared attention modules (no mask argument).  Attention
weights are optional per layer/step; when labels are supplied the shifted
next-token cross-entropy loss masks prefix and padding positions with ``-100``.
Initialization is owned by the model through a single ``WeightInitializer``
policy (GPT-2-style fresh initialization by default).
"""

from __future__ import annotations

from typing import Optional, Sequence, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from compgen.models.initialization import GPT2Initializer, WeightInitializer


def _mark_residual_scale(ffn: nn.Module) -> None:
    """Tag a feed-forward block's final linear projection as residual output."""
    target = None
    if hasattr(ffn, "net") and isinstance(ffn.net, nn.Sequential):
        for child in reversed(ffn.net):
            if isinstance(child, nn.Linear):
                target = child
                break
    elif hasattr(ffn, "blocks"):
        for block in reversed(ffn.blocks):
            for child in reversed(list(block.children())):
                if isinstance(child, nn.Linear):
                    target = child
                    break
            if target is not None:
                break
    if target is not None:
        setattr(target, "_residual_scale", True)


class CompositionModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        attention_modules: Sequence[nn.Module],
        ffns: Optional[Sequence[nn.Module]] = None,
        memory_ffns: Optional[Sequence[nn.Module]] = None,
        hidden_dim: int = 768,
        num_layers: int = 4,
        num_heads: int = 12,
        dropout_rate: float = 0.1,
        use_norm: bool = True,
        no_mlp: bool = False,
        share_mlp: bool = False,
        add_recurrence: bool = False,
        re_embed: bool = False,
        re_embed_temp: float = 1.0,
        add_memory: bool = False,
        memory_dim: int = 1536,
        relation_mean_shift: bool = False,
        id_relation_ids: Sequence[int] = (),
        ood_relation_ids: Sequence[int] = (),
        eps: float = 1e-5,
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
        initializer: Type[WeightInitializer] = GPT2Initializer,
    ):
        super().__init__()
        if vocab_size <= 0 or block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        if len(attention_modules) != num_layers:
            raise ValueError(
                "attention_modules must supply one constructed module per layer"
            )
        if not all(isinstance(module, nn.Module) for module in attention_modules):
            raise TypeError(
                "attention_modules must be constructed nn.Module instances, not names"
            )
        if re_embed and not add_recurrence:
            raise ValueError("re_embed requires add_recurrence")
        if share_mlp and add_memory:
            raise ValueError("share_mlp and add_memory are mutually exclusive")
        if add_memory and num_layers % 2 != 0:
            raise ValueError("add_memory requires an even number of layers")

        self.vocab_size = vocab_size
        self.block_size = block_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.use_norm = use_norm
        self.no_mlp = bool(no_mlp)
        self.share_mlp = share_mlp
        self.add_recurrence = add_recurrence
        self.re_embed = re_embed
        self.re_embed_temp = re_embed_temp
        self.add_memory = add_memory
        self.memory_dim = memory_dim
        self.relation_mean_shift = relation_mean_shift
        self.dtype = dtype
        self.device = device
        self.name = f"composition_h{hidden_dim}_l{num_layers}_heads{num_heads}"

        self.wte = nn.Embedding(vocab_size, hidden_dim, dtype=dtype, device=device)
        self.wpe = nn.Embedding(block_size, hidden_dim, dtype=dtype, device=device)
        self.drop = nn.Dropout(dropout_rate)

        self.attentions = nn.ModuleList(list(attention_modules))

        if self.no_mlp:
            self.ffns = None
            self.shared_ffn = None
        elif ffns is None:
            raise ValueError("ffns are required unless no_mlp is True")
        elif share_mlp:
            if len(ffns) < 1:
                raise ValueError("share_mlp requires at least one FFN module")
            self.shared_ffn = ffns[0]
            self.ffns = nn.ModuleList([self.shared_ffn])
        else:
            if len(ffns) != num_layers:
                raise ValueError("ffns must supply one module per layer")
            self.ffns = nn.ModuleList(list(ffns))
            self.shared_ffn = None

        if self.ffns is not None:
            for ffn in self.ffns:
                _mark_residual_scale(ffn)

        if add_memory:
            if not memory_ffns:
                raise ValueError("add_memory requires memory_ffns")
            self.memory_ffns = nn.ModuleList(list(memory_ffns))
            for memory in self.memory_ffns:
                _mark_residual_scale(memory)
        else:
            self.memory_ffns = None

        if use_norm:
            self.norm1 = nn.ModuleList([
                nn.LayerNorm(hidden_dim, eps=eps, dtype=dtype, device=device)
                for _ in range(num_layers)
            ])
            self.norm2 = nn.ModuleList([
                nn.LayerNorm(hidden_dim, eps=eps, dtype=dtype, device=device)
                for _ in range(num_layers)
            ]) if not self.no_mlp else None
            self.ln_f = nn.LayerNorm(hidden_dim, eps=eps, dtype=dtype, device=device)
        else:
            self.norm1 = None
            self.norm2 = None
            self.ln_f = None

        self.lm_head = nn.Linear(
            hidden_dim, vocab_size, bias=False, dtype=dtype, device=device
        )

        if not isinstance(initializer, type) or not issubclass(initializer, WeightInitializer):
            raise TypeError("initializer must be a WeightInitializer subclass")
        if issubclass(initializer, GPT2Initializer):
            self.initializer = initializer(num_layers=num_layers)
        else:
            self.initializer = initializer()
        self._init_weights()
        # Tie input and output embeddings (the reference GPT-2 lm_head is tied).
        self.lm_head.weight = self.wte.weight

        self.id_relation_ids = tuple(int(i) for i in id_relation_ids)
        self.ood_relation_ids = tuple(int(i) for i in ood_relation_ids)

    def _init_weights(self) -> None:
        """Apply the model's single initialization policy to the whole model."""
        self.initializer(self)

    def apply_relation_mean_shift(self) -> None:
        """Shift OOD relation rows of the output head toward ID mean/scale."""
        if not self.relation_mean_shift:
            return
        if not self.id_relation_ids or not self.ood_relation_ids:
            raise ValueError(
                "relation_mean_shift requires non-empty id_relation_ids and "
                "ood_relation_ids"
            )
        weight = self.lm_head.weight.data
        id_rows = weight[list(self.id_relation_ids)]
        ood_rows = weight[list(self.ood_relation_ids)]
        mean_id = torch.mean(id_rows, dim=0)
        mean_ood = torch.mean(ood_rows, dim=0)
        std_id = torch.std(id_rows, dim=0)
        std_ood = torch.std(ood_rows, dim=0)
        weight[list(self.ood_relation_ids)] = (
            (ood_rows - mean_ood) / std_ood * std_id + mean_id
        )

    def _ffn_for(self, layer_index: int) -> nn.Module:
        if self.share_mlp:
            return self.shared_ffn
        return self.ffns[layer_index]

    def _causal_bias(self, length: int, dtype: torch.dtype, device: torch.device):
        bias = torch.full(
            (length, length), float("-inf"), dtype=dtype, device=device
        )
        # Keep score[i, j] for j <= i, mask future keys j > i.
        return torch.triu(bias, diagonal=1)[None, None, :, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape (batch, sequence_length)")
        length = input_ids.shape[1]
        if length > self.block_size:
            raise ValueError(
                f"sequence length {length} exceeds block_size {self.block_size}"
            )
        device = input_ids.device
        hidden = self.wte(input_ids)
        positions = torch.arange(length, device=device).unsqueeze(0)
        hidden = hidden + self.wpe(positions)
        hidden = self.drop(hidden)
        causal_bias = self._causal_bias(length, hidden.dtype, device)

        recur_steps = 2 if self.add_recurrence else 1
        attentions = [] if return_attention else None
        for step in range(recur_steps):
            if self.re_embed and step > 0:
                embed_logits = torch.matmul(hidden, self.wte.weight.transpose(0, 1))
                embed_weights = torch.softmax(
                    self.re_embed_temp * embed_logits, dim=-1
                )
                hidden = hidden + torch.matmul(embed_weights, self.wte.weight)
            for layer_index in range(self.num_layers):
                x = self.norm1[layer_index](hidden) if self.use_norm else hidden
                attn_out, attn_weights = self.attentions[layer_index](
                    hidden_state=x, score_bias=causal_bias
                )
                hidden = hidden + self.drop(attn_out)
                if return_attention:
                    attentions.append(attn_weights)
                if not self.no_mlp:
                    x = (
                        self.norm2[layer_index](hidden)
                        if self.use_norm
                        else hidden
                    )
                    ffn_out = self._ffn_for(layer_index)(x)
                    if self.add_memory:
                        memory = self.memory_ffns[
                            layer_index % len(self.memory_ffns)
                        ]
                        ffn_out = ffn_out + memory(x)
                    hidden = hidden + self.drop(ffn_out)

        if self.ln_f is not None:
            hidden = self.ln_f(hidden)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if return_attention:
            if labels is not None:
                return logits, loss, attentions
            return logits, attentions
        if labels is not None:
            return logits, loss
        return logits
