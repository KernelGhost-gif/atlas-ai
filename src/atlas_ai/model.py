"""Decoder-only Transformer architectures implemented directly in PyTorch.

Supports:
- ``atlas_v1``: LayerNorm + learned positional embeddings + GELU MLP (legacy checkpoints).
- ``atlas_v2``: RMSNorm + Rotary Position Embeddings (RoPE) + SwiGLU FFN (default for new runs).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

SUPPORTED_ARCHITECTURES = ("atlas_v1", "atlas_v2")
KVCache = tuple[torch.Tensor, torch.Tensor]


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 192
    n_embd: int = 160
    n_layer: int = 4
    n_head: int = 4
    dropout: float = 0.1
    architecture: str = "atlas_v1"
    rope_theta: float = 10000.0

    def validate(self) -> None:
        if self.vocab_size < 2 or self.block_size < 2:
            raise ValueError("vocab_size and block_size must both be at least 2")
        if self.n_head < 1 or self.n_layer < 1:
            raise ValueError("n_head and n_layer must be positive")
        if self.n_embd < 4 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be >= 4 and divisible by n_head")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture {self.architecture!r}; "
                f"expected one of {SUPPORTED_ARCHITECTURES}."
            )
        if self.architecture == "atlas_v2":
            head_dim = self.n_embd // self.n_head
            if head_dim % 2 != 0:
                raise ValueError(
                    "atlas_v2 requires an even head dimension (n_embd // n_head) for RoPE."
                )
            if self.rope_theta <= 0:
                raise ValueError("rope_theta must be positive.")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (uses fused F.rms_norm when available)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        input_dtype = x.dtype
        normed = x.float()
        normed = normed * torch.rsqrt(normed.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embeddings (RoPE) for causal self-attention."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        freqs = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def rotate_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(2)
        end = position_offset + seq_len
        if end > self.cos_cached.size(0):
            raise ValueError(
                f"RoPE position {end} exceeds cached block_size={self.cos_cached.size(0)}"
            )
        cos = self.cos_cached[position_offset:end].unsqueeze(0).unsqueeze(0).to(q.dtype)
        sin = self.sin_cached[position_offset:end].unsqueeze(0).unsqueeze(0).to(q.dtype)

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            first, second = tensor.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            return tensor * cos + rotated * sin

        return rotate(q), rotate(k)


def _swiglu_hidden_dim(n_embd: int) -> int:
    """Compute a SwiGLU hidden size matching ~8/3 * n_embd, aligned for tensor cores."""
    raw = int(8 * n_embd / 3)
    if n_embd >= 64:
        return max(n_embd, ((raw + 63) // 64) * 64)
    return max(n_embd, ((raw + 7) // 8) * 8)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.rope = rope
        use_bias = config.architecture == "atlas_v1"
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=use_bias)
        self.projection = nn.Linear(config.n_embd, config.n_embd, bias=use_bias)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        batch, steps, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        past_len = past_kv[0].size(2) if past_kv is not None else 0

        if self.rope is not None:
            q, k = self.rope.rotate_qk(q, k, position_offset=past_len)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        next_kv = (k, v) if use_cache else None
        total_len = k.size(2)
        dropout_p = self.dropout if self.training else 0.0

        if past_kv is None:
            attended = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        elif steps == 1:
            # Single new query token can attend to every cached key and itself.
            attended = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=False
            )
        else:
            q_positions = torch.arange(past_len, past_len + steps, device=x.device).unsqueeze(1)
            k_positions = torch.arange(total_len, device=x.device).unsqueeze(0)
            attn_mask = k_positions <= q_positions
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False
            )

        attended = attended.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.projection(attended), next_kv


class FeedForward(nn.Module):
    """Legacy GELU feed-forward network used by atlas_v1."""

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


class SwiGLUFFN(nn.Module):
    """Gated SwiGLU feed-forward network used by atlas_v2."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = _swiglu_hidden_dim(config.n_embd)
        self.gate_up = nn.Linear(config.n_embd, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.down(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding | None = None) -> None:
        super().__init__()
        if config.architecture == "atlas_v2":
            self.norm_attention: nn.Module = RMSNorm(config.n_embd)
            self.norm_feed_forward: nn.Module = RMSNorm(config.n_embd)
            self.feed_forward: nn.Module = SwiGLUFFN(config)
        else:
            self.norm_attention = nn.LayerNorm(config.n_embd)
            self.norm_feed_forward = nn.LayerNorm(config.n_embd)
            self.feed_forward = FeedForward(config)
        self.attention = CausalSelfAttention(config, rope=rope)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        attended, next_kv = self.attention(
            self.norm_attention(x),
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attended
        x = x + self.feed_forward(self.norm_feed_forward(x))
        return x, next_kv


def _ban_repeated_ngrams(
    next_logits: torch.Tensor,
    generated: torch.Tensor,
    ngram_size: int,
) -> None:
    """Suppress tokens that would recreate any previously observed n-gram."""
    if ngram_size < 2 or generated.size(1) < ngram_size - 1:
        return
    prefix_len = ngram_size - 1
    for batch_index in range(generated.size(0)):
        tokens = generated[batch_index].tolist()
        if len(tokens) < ngram_size:
            continue
        seen: dict[tuple[int, ...], set[int]] = defaultdict(set)
        for index in range(len(tokens) - ngram_size + 1):
            prefix = tuple(tokens[index : index + prefix_len])
            seen[prefix].add(tokens[index + prefix_len])
        current_prefix = tuple(tokens[-prefix_len:])
        banned = seen.get(current_prefix)
        if banned:
            banned_ids = [tok for tok in banned if 0 <= tok < next_logits.size(-1)]
            if banned_ids:
                next_logits[batch_index, banned_ids] = float("-inf")


def _apply_dry_penalty(
    next_logits: torch.Tensor,
    generated: torch.Tensor,
    dry_multiplier: float,
    dry_base: float,
    dry_allowed_length: int,
    dry_penalty_last_n: int,
    exempt_token_ids: set[int] | None = None,
) -> None:
    """Apply DRY (Don't Repeat Yourself) suffix-matching penalty.

    Penalizes only tokens that would extend a repeated multi-token pattern
    already observed in the recent context, leaving normal vocabulary intact.
    """
    if dry_multiplier <= 0.0 or dry_allowed_length < 1:
        return
    exempt = exempt_token_ids or set()
    vocab_size = next_logits.size(-1)
    for batch_index in range(generated.size(0)):
        window = generated[batch_index, -max(dry_penalty_last_n, 2) :].tolist()
        length = len(window)
        if length < dry_allowed_length + 1:
            continue
        last_token = window[-1]
        best_match_by_next: dict[int, int] = {}
        # Scan all prior occurrences of the current final token.
        for index in range(length - 2, -1, -1):
            if window[index] != last_token:
                continue
            next_tok = window[index + 1]
            if next_tok in exempt or not (0 <= next_tok < vocab_size):
                continue
            match_len = 1
            while (
                index - match_len >= 0
                and length - 1 - match_len >= 0
                and window[index - match_len] == window[length - 1 - match_len]
                and match_len < 32
            ):
                match_len += 1
            if match_len >= dry_allowed_length:
                prev = best_match_by_next.get(next_tok, 0)
                if match_len > prev:
                    best_match_by_next[next_tok] = match_len

        for tok, match_len in best_match_by_next.items():
            exponent = min(match_len - dry_allowed_length, 12)
            penalty = dry_multiplier * (dry_base**exponent)
            next_logits[batch_index, tok] -= penalty


def _apply_repetition_controls(
    next_logits: torch.Tensor,
    generated: torch.Tensor,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    no_repeat_ngram_size: int = 0,
    repetition_window: int = 128,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_penalty_last_n: int = 128,
    stop_token_ids: set[int] | None = None,
) -> torch.Tensor:
    """Apply repetition, frequency, presence, DRY and n-gram anti-loop penalties."""
    if repetition_penalty > 1.0 or frequency_penalty > 0.0 or presence_penalty > 0.0:
        for batch_index in range(generated.size(0)):
            window = generated[batch_index, -repetition_window:]
            unique_tokens, counts = torch.unique(window, return_counts=True)
            selected = next_logits[batch_index, unique_tokens]
            if repetition_penalty > 1.0:
                selected = torch.where(
                    selected > 0,
                    selected / repetition_penalty,
                    selected * repetition_penalty,
                )
            if frequency_penalty > 0.0:
                selected = selected - counts.to(selected.dtype) * frequency_penalty
            if presence_penalty > 0.0:
                selected = selected - presence_penalty
            next_logits[batch_index, unique_tokens] = selected

    if dry_multiplier > 0.0:
        _apply_dry_penalty(
            next_logits,
            generated,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            exempt_token_ids=stop_token_ids,
        )

    if no_repeat_ngram_size >= 2:
        _ban_repeated_ngrams(next_logits, generated, no_repeat_ngram_size)
    return next_logits


def _sample_next_token(
    next_logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float = 0.0,
) -> torch.Tensor:
    """Select the next token ID with greedy, top-k, min-p and/or nucleus sampling."""
    if temperature <= 0:
        return torch.argmax(next_logits, dim=-1, keepdim=True)

    scaled = next_logits / max(temperature, 1e-5)
    # Guard against rows where every logit was masked to -inf by anti-loop rules.
    all_masked = ~torch.isfinite(scaled).any(dim=-1, keepdim=True)
    if all_masked.any():
        scaled = torch.where(all_masked, next_logits, scaled)

    if top_k > 0:
        k = min(top_k, scaled.size(-1))
        threshold = torch.topk(scaled, k).values[:, [-1]]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
    if min_p > 0.0:
        probs = F.softmax(scaled, dim=-1)
        max_prob = probs.max(dim=-1, keepdim=True).values
        keep = probs >= (min_p * max_prob)
        # Always keep at least the single highest-probability token.
        top_index = torch.argmax(probs, dim=-1, keepdim=True)
        keep.scatter_(-1, top_index, True)
        scaled = scaled.masked_fill(~keep, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        remove = cumulative_probs - sorted_probs >= top_p
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(
            -1, sorted_indices, sorted_logits
        )
    probabilities = F.softmax(scaled, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


class AtlasModel(nn.Module):
    """Autoregressive language model; all parameters start from random initialization."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        if config.architecture == "atlas_v2":
            head_dim = config.n_embd // config.n_head
            self.rope: RotaryEmbedding | None = RotaryEmbedding(
                head_dim=head_dim,
                max_seq_len=config.block_size,
                theta=config.rope_theta,
            )
            self.position_embedding: nn.Embedding | None = None
            self.final_norm: nn.Module = RMSNorm(config.n_embd)
        else:
            self.rope = None
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
            self.final_norm = nn.LayerNorm(config.n_embd)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config, rope=self.rope) for _ in range(config.n_layer)
        )
        self.language_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(self._initialize)
        for name, parameter in self.named_parameters():
            if (
                name.endswith("projection.weight")
                or name.endswith("layers.2.weight")
                or name.endswith("down.weight")
            ):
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

    def count_parameters(self, non_embedding: bool = False) -> int:
        total = sum(parameter.numel() for parameter in self.parameters())
        if non_embedding:
            total -= self.token_embedding.weight.numel()
            if self.position_embedding is not None:
                total -= self.position_embedding.weight.numel()
        return total

    def parameter_groups(self, weight_decay: float) -> list[dict[str, object]]:
        """Group weights so norms, biases and embeddings are excluded from decay."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        seen: set[int] = set()
        no_decay_ids: set[int] = {id(self.token_embedding.weight)}
        if self.position_embedding is not None:
            no_decay_ids.add(id(self.position_embedding.weight))

        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if (
                id(param) in no_decay_ids
                or param.ndim < 2
                or name.endswith(".bias")
                or "norm" in name
            ):
                no_decay.append(param)
            else:
                decay.append(param)

        groups: list[dict[str, object]] = []
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    def _run_blocks(
        self,
        token_ids: torch.Tensor,
        past_kvs: list[KVCache] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[KVCache] | None]:
        _, steps = token_ids.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if past_len + steps > self.config.block_size:
            raise ValueError(
                f"Sequence length {past_len + steps} exceeds block_size={self.config.block_size}"
            )
        x = self.token_embedding(token_ids)
        if self.position_embedding is not None:
            positions = torch.arange(past_len, past_len + steps, device=token_ids.device)
            x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x)

        next_kvs: list[KVCache] | None = [] if use_cache else None
        for index, block in enumerate(self.blocks):
            layer_past = past_kvs[index] if past_kvs is not None else None
            x, layer_kv = block(x, past_kv=layer_past, use_cache=use_cache)
            if next_kvs is not None:
                assert layer_kv is not None
                next_kvs.append(layer_kv)
        return self.language_head(self.final_norm(x)), next_kvs

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits, _ = self._run_blocks(token_ids, past_kvs=None, use_cache=False)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
        return logits, loss

    def forward_with_cache(
        self,
        token_ids: torch.Tensor,
        past_kvs: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, list[KVCache]]:
        """Forward pass returning logits and updated KV cache for fast generation."""
        logits, next_kvs = self._run_blocks(token_ids, past_kvs=past_kvs, use_cache=True)
        assert next_kvs is not None
        return logits, next_kvs

    def _validate_generation_args(
        self,
        max_new_tokens: int,
        top_p: float,
        min_p: float,
        repetition_penalty: float,
        frequency_penalty: float,
        presence_penalty: float,
        no_repeat_ngram_size: int,
        dry_multiplier: float,
        dry_base: float,
    ) -> None:
        if not 0.0 <= top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be between 0 and 1")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1")
        if frequency_penalty < 0.0 or presence_penalty < 0.0:
            raise ValueError("frequency_penalty and presence_penalty must be non-negative")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size must be non-negative")
        if dry_multiplier < 0.0 or dry_base < 1.0:
            raise ValueError("dry_multiplier must be >= 0 and dry_base must be >= 1")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

    @torch.inference_mode()
    def generate_stream(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 160,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        min_p: float = 0.0,
        repetition_penalty: float = 1.1,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n: int = 128,
        stop_token_ids: list[int] | None = None,
        suppress_token_ids: list[int] | None = None,
    ) -> Iterator[torch.Tensor]:
        """Yield generated token IDs one step at a time using KV caching."""
        self._validate_generation_args(
            max_new_tokens,
            top_p,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            no_repeat_ngram_size,
            dry_multiplier,
            dry_base,
        )
        if max_new_tokens == 0:
            return

        self.eval()
        generated = token_ids
        stop_ids = set(stop_token_ids or [])
        suppress_ids = [
            token for token in (suppress_token_ids or [])
            if 0 <= token < self.config.vocab_size
        ]

        past_kvs: list[KVCache] | None = None
        cached_len = 0

        for step in range(max_new_tokens):
            if step == 0 or past_kvs is None or cached_len >= self.config.block_size:
                context = generated[:, -self.config.block_size :]
                logits, past_kvs = self.forward_with_cache(context, past_kvs=None)
                cached_len = context.size(1)
            else:
                logits, past_kvs = self.forward_with_cache(generated[:, -1:], past_kvs=past_kvs)
                cached_len += 1

            next_logits = logits[:, -1, :].clone()
            if suppress_ids:
                next_logits[:, suppress_ids] = float("-inf")

            next_logits = _apply_repetition_controls(
                next_logits,
                generated,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                dry_multiplier=dry_multiplier,
                dry_base=dry_base,
                dry_allowed_length=dry_allowed_length,
                dry_penalty_last_n=dry_penalty_last_n,
                stop_token_ids=stop_ids,
            )
            # If anti-loop rules masked every valid token, fall back to raw logits minus suppressed.
            if not torch.isfinite(next_logits).any():
                next_logits = logits[:, -1, :].clone()
                if suppress_ids:
                    next_logits[:, suppress_ids] = float("-inf")

            next_token = _sample_next_token(next_logits, temperature, top_k, top_p, min_p)
            generated = torch.cat((generated, next_token), dim=1)
            yield next_token
            if stop_ids and any(int(value) in stop_ids for value in next_token.flatten()):
                break

    @torch.inference_mode()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 160,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        min_p: float = 0.0,
        repetition_penalty: float = 1.1,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n: int = 128,
        stop_token_ids: list[int] | None = None,
        suppress_token_ids: list[int] | None = None,
    ) -> torch.Tensor:
        produced = list(
            self.generate_stream(
                token_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                dry_multiplier=dry_multiplier,
                dry_base=dry_base,
                dry_allowed_length=dry_allowed_length,
                dry_penalty_last_n=dry_penalty_last_n,
                stop_token_ids=stop_token_ids,
                suppress_token_ids=suppress_token_ids,
            )
        )
        if not produced:
            return token_ids[:, :0]
        return torch.cat(produced, dim=1)
