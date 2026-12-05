"""A decoder-only Transformer implemented directly in PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 192
    n_embd: int = 160
    n_layer: int = 4
    n_head: int = 4
    dropout: float = 0.1

    def validate(self) -> None:
        if self.vocab_size < 2 or self.block_size < 2:
            raise ValueError("vocab_size and block_size must both be at least 2")
        if self.n_head < 1 or self.n_layer < 1:
            raise ValueError("n_head and n_layer must be positive")
        if self.n_embd < 4 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be >= 4 and divisible by n_head")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.projection = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.projection(attended)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = 4 * config.n_embd
        self.layers = nn.Sequential(
            nn.Linear(config.n_embd, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.norm_feed_forward = nn.LayerNorm(config.n_embd)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm_attention(x))
        return x + self.feed_forward(self.norm_feed_forward(x))


class AtlasModel(nn.Module):
    """Autoregressive language model; all parameters start from random initialization."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*(TransformerBlock(config) for _ in range(config.n_layer)))
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.language_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(self._initialize)
        for name, parameter in self.named_parameters():
            if name.endswith("projection.weight") or name.endswith("layers.2.weight"):
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=0.02 / (2 * config.n_layer) ** 0.5,
                )

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, steps = token_ids.shape
        if steps > self.config.block_size:
            raise ValueError(
                f"Sequence length {steps} exceeds block_size={self.config.block_size}"
            )
        positions = torch.arange(steps, device=token_ids.device)
        x = self.embedding_dropout(
            self.token_embedding(token_ids) + self.position_embedding(positions)
        )
        x = self.final_norm(self.blocks(x))
        logits = self.language_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 160,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_token_ids: list[int] | None = None,
        suppress_token_ids: list[int] | None = None,
    ) -> torch.Tensor:
        if not 0.0 <= top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

        self.eval()
        generated = token_ids
        stop_ids = set(stop_token_ids or [])
        suppress_ids = [
            token for token in (suppress_token_ids or [])
            if 0 <= token < self.config.vocab_size
        ]

        for _ in range(max_new_tokens):
            context = generated[:, -self.config.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :]

            if suppress_ids:
                next_logits[:, suppress_ids] = float("-inf")

            if repetition_penalty > 1.0:
                for batch_index in range(generated.size(0)):
                    recent = torch.unique(generated[batch_index, -64:])
                    selected = next_logits[batch_index, recent]
                    adjusted = torch.where(
                        selected > 0,
                        selected / repetition_penalty,
                        selected * repetition_penalty,
                    )
                    next_logits[batch_index, recent] = adjusted

            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / max(temperature, 1e-5)
                if top_k > 0:
                    k = min(top_k, next_logits.size(-1))
                    threshold = torch.topk(next_logits, k).values[:, [-1]]
                    next_logits = next_logits.masked_fill(
                        next_logits < threshold,
                        float("-inf"),
                    )
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        next_logits, descending=True, dim=-1
                    )
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = sorted_probs.cumsum(dim=-1)
                    remove = cumulative_probs - sorted_probs >= top_p
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    next_logits = torch.full_like(next_logits, float("-inf")).scatter(
                        -1, sorted_indices, sorted_logits
                    )
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            generated = torch.cat((generated, next_token), dim=1)
            if stop_ids and any(int(value) in stop_ids for value in next_token.flatten()):
                break

        return generated[:, token_ids.shape[1] :]
