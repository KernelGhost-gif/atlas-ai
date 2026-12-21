"""Train Atlas from random initialization using next-token prediction."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from atlas_ai.data import DEFAULT_SYSTEM_PROMPT, load_pretrain_texts, load_training_texts
from atlas_ai.model import SUPPORTED_ARCHITECTURES, AtlasModel, ModelConfig
from atlas_ai.tokenizer import SPECIAL_TO_ID, BPETokenizer

CURRENT_LOSS_MODE = "assistant_context_windows_v3"
LM_LOSS_MODE = "lm_pretrain_v1"
CURRENT_VALIDATION_MODE = "fixed_validation_windows_v1"
SUPPORTED_RESUME_LOSS_MODES = {
    "assistant_only_v1",
    "assistant_context_windows_v2",
    CURRENT_LOSS_MODE,
    LM_LOSS_MODE,
}


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if requested == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _select_precision(requested: str, device: torch.device) -> str:
    if device.type != "cuda":
        return "fp32"
    if requested == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp32"
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        return "fp16"
    return requested


def split_texts(
    texts: list[str],
    validation_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be greater than 0 and less than 0.5.")
    if len(texts) < 2:
        raise ValueError("At least two conversations are required for a held-out validation set.")
    indices = list(range(len(texts)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(texts) * validation_fraction))
    validation_count = min(validation_count, len(texts) - 1)
    validation_ids = set(indices[:validation_count])
    train_texts = [text for index, text in enumerate(texts) if index not in validation_ids]
    validation_texts = [text for index, text in enumerate(texts) if index in validation_ids]
    return train_texts, validation_texts


def assistant_target_mask(token_ids: torch.Tensor) -> torch.Tensor:
    """Mark assistant body tokens; never score system/user prompts or role markers."""
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional tensor")

    assistant_id = SPECIAL_TO_ID["<|assistant|>"]
    reset_ids = {
        SPECIAL_TO_ID["<|pad|>"],
        SPECIAL_TO_ID["<|system|>"],
        SPECIAL_TO_ID["<|user|>"],
    }
    end_of_turn_id = SPECIAL_TO_ID["<|eot|>"]
    mask = torch.zeros_like(token_ids, dtype=torch.bool)
    in_assistant = False
    for index, raw_token in enumerate(token_ids.tolist()):
        token = int(raw_token)
        if token == assistant_id:
            in_assistant = True
        elif token == end_of_turn_id:
            mask[index] = in_assistant
            in_assistant = False
        elif token in reset_ids:
            in_assistant = False
        else:
            mask[index] = in_assistant
    return mask


def encode_training_texts(
    texts: list[str],
    tokenizer: BPETokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_ids: list[int] = []
    for text in texts:
        token_ids.extend(tokenizer.encode(text))
    tokens = torch.tensor(token_ids, dtype=torch.long)
    return tokens, assistant_target_mask(tokens)


def _assistant_window_offsets(
    token_ids: list[int],
    assistant_mask: torch.Tensor,
    block_size: int,
) -> list[int]:
    """Choose windows whose targets start at assistant replies, not arbitrary text."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2.")
    if len(token_ids) <= block_size + 1:
        return []

    assistant_id = SPECIAL_TO_ID["<|assistant|>"]
    end_of_turn_id = SPECIAL_TO_ID["<|eot|>"]
    max_start = len(token_ids) - block_size - 1
    context_budget = max(1, block_size // 2)
    # Each window supervises block_size - context_budget + 1 response positions.
    # Advance by that coverage width so consecutive windows never leave target gaps.
    response_window_stride = block_size - context_budget + 1
    mask = assistant_mask.tolist()
    starts: set[int] = set()

    index = 0
    while index < len(token_ids):
        if token_ids[index] != assistant_id:
            index += 1
            continue

        response_start = index + 1
        response_end = response_start
        while (
            response_end < len(token_ids)
            and token_ids[response_end] != end_of_turn_id
        ):
            response_end += 1
        if response_end >= len(token_ids):
            break

        for target_position in range(
            response_start,
            response_end + 1,
            response_window_stride,
        ):
            window_start = min(
                max(0, target_position - context_budget),
                max_start,
            )
            if not (window_start < target_position <= window_start + block_size):
                continue
            target_slice = mask[
                window_start + 1 : window_start + block_size + 1
            ]
            if any(target_slice):
                starts.add(window_start)

        index = response_end + 1

    return sorted(starts)


def encode_training_corpus(
    texts: list[str],
    tokenizer: BPETokenizer,
    block_size: int,
    return_groups: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]
):
    """Encode each conversation separately and build response-aligned windows."""
    token_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    window_starts: list[int] = []
    groups: list[tuple[int, int]] = []
    offset = 0

    for text in texts:
        token_ids = tokenizer.encode(text)
        if not token_ids:
            continue
        tokens = torch.tensor(token_ids, dtype=torch.long)
        assistant_mask = assistant_target_mask(tokens)
        if len(token_ids) <= block_size + 1:
            padding_count = block_size + 2 - len(token_ids)
            token_ids.extend([SPECIAL_TO_ID["<|pad|>"]] * padding_count)
            tokens = torch.tensor(token_ids, dtype=torch.long)
            assistant_mask = torch.cat(
                (
                    assistant_mask,
                    torch.zeros(padding_count, dtype=torch.bool),
                )
            )
        local_starts = _assistant_window_offsets(
            token_ids,
            assistant_mask,
            block_size,
        )
        token_parts.append(tokens)
        mask_parts.append(assistant_mask)
        if local_starts:
            group_begin = len(window_starts)
            window_starts.extend(offset + start for start in local_starts)
            groups.append((group_begin, len(window_starts)))
        offset += len(token_ids)

    if not token_parts:
        raise ValueError("No tokens were produced by the training corpus.")

    data_tensor = torch.cat(token_parts)
    mask_tensor = torch.cat(mask_parts)
    starts_tensor = torch.tensor(window_starts, dtype=torch.long)
    if return_groups:
        return data_tensor, mask_tensor, starts_tensor, groups
    return data_tensor, mask_tensor, starts_tensor


def encode_pretrain_corpus(
    texts: list[str],
    tokenizer: BPETokenizer,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Encode plain-text documents into full-token language-modeling windows."""
    pad_id = SPECIAL_TO_ID["<|pad|>"]
    token_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    window_starts: list[int] = []
    groups: list[tuple[int, int]] = []
    offset = 0

    for text in texts:
        token_ids = tokenizer.encode(text)
        if len(token_ids) < 2:
            continue
        real_len = len(token_ids)
        if real_len <= block_size + 1:
            padding_count = block_size + 2 - real_len
            token_ids.extend([pad_id] * padding_count)
            tokens = torch.tensor(token_ids, dtype=torch.long)
            mask = torch.cat(
                (
                    torch.ones(real_len, dtype=torch.bool),
                    torch.zeros(padding_count, dtype=torch.bool),
                )
            )
            local_starts = [0]
        else:
            tokens = torch.tensor(token_ids, dtype=torch.long)
            mask = torch.ones(real_len, dtype=torch.bool)
            max_start = real_len - block_size - 1
            local_starts = list(range(0, max_start + 1, block_size))
            if local_starts[-1] != max_start:
                local_starts.append(max_start)

        token_parts.append(tokens)
        mask_parts.append(mask)
        group_begin = len(window_starts)
        window_starts.extend(offset + start for start in local_starts)
        groups.append((group_begin, len(window_starts)))
        offset += len(token_ids)

    if not token_parts:
        raise ValueError("No tokens were produced by the pretraining corpus.")

    return (
        torch.cat(token_parts),
        torch.cat(mask_parts),
        torch.tensor(window_starts, dtype=torch.long),
        groups,
    )


def sample_window_starts(
    valid_starts: torch.Tensor,
    batch_size: int,
    *,
    conversation_groups: list[tuple[int, int]] | None = None,
    sampling_mode: str = "balanced",
) -> torch.Tensor:
    """Sample training windows either uniformly per conversation or per window."""
    if valid_starts.numel() == 0:
        raise RuntimeError("No assistant-aligned windows are available.")
    if sampling_mode == "balanced" and conversation_groups:
        group_indices = torch.randint(len(conversation_groups), (batch_size,)).tolist()
        picked = [
            int(torch.randint(lo, hi, (1,)).item())
            for lo, hi in (conversation_groups[idx] for idx in group_indices)
        ]
        return valid_starts[torch.tensor(picked, dtype=torch.long)]
    return valid_starts[torch.randint(valid_starts.numel(), (batch_size,))]


def fingerprint_texts(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def select_validation_windows(
    valid_starts: torch.Tensor,
    batch_size: int,
    eval_steps: int,
    seed: int,
) -> torch.Tensor:
    """Select one reproducible validation sample without consuming training RNG."""
    if valid_starts.ndim != 1 or valid_starts.numel() == 0:
        raise ValueError("valid_starts must be a non-empty one-dimensional tensor.")
    if batch_size < 1 or eval_steps < 1:
        raise ValueError("batch_size and eval_steps must be positive.")

    sample_count = min(valid_starts.numel(), batch_size * eval_steps)
    generator = torch.Generator(device=valid_starts.device)
    generator.manual_seed(seed)
    indices = torch.randperm(
        valid_starts.numel(),
        generator=generator,
        device=valid_starts.device,
    )[:sample_count]
    return valid_starts[indices].sort().values


def fingerprint_validation_sample(
    validation_texts: list[str],
    selected_starts: torch.Tensor,
    args: argparse.Namespace,
) -> str:
    """Fingerprint the data and settings that define the fixed validation sample."""
    digest = hashlib.sha256()
    digest.update(fingerprint_texts(validation_texts).encode("ascii"))
    settings = {
        "validation_mode": CURRENT_VALIDATION_MODE,
        "seed": int(args.seed),
        "validation_fraction": float(args.val_fraction),
        "max_tokens": int(args.max_tokens),
        "block_size": int(args.block_size),
        "batch_size": int(args.batch_size),
        "eval_steps": int(args.eval_steps),
    }
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    for start in selected_starts.tolist():
        digest.update(int(start).to_bytes(8, "little", signed=False))
    return digest.hexdigest()


def save_checkpoint(
    output: Path,
    model: AtlasModel,
    tokenizer: BPETokenizer,
    step: int,
    optimizer: torch.optim.Optimizer,
    dataset_fingerprint: str,
    validation_fingerprint: str,
    best_val_loss: float,
    args: argparse.Namespace,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    loss_mode: str = CURRENT_LOSS_MODE,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "loss_mode": loss_mode,
        "validation_mode": CURRENT_VALIDATION_MODE,
        "validation_fingerprint": validation_fingerprint,
        "model_config": model.config.__dict__,
        "model_state": model.state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": step,
        "optimizer_state": optimizer.state_dict(),
        "dataset_fingerprint": dataset_fingerprint,
        "best_val_loss": best_val_loss,
        "system_prompt": system_prompt,
        "training_args": vars(args),
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    checkpoint_tmp = output / "atlas.pt.tmp"
    tokenizer_tmp = output / "tokenizer.json.tmp"
    torch.save(payload, checkpoint_tmp)
    tokenizer_tmp.write_text(
        json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tokenizer_tmp.replace(output / "tokenizer.json")
    checkpoint_tmp.replace(output / "atlas.pt")


def _restore_rng_state(checkpoint: dict[str, Any]) -> None:
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )


def compute_unlikelihood_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    window: int = 24,
) -> torch.Tensor:
    """Penalize assigning probability to recently repeated non-target tokens.

    Implements token-level unlikelihood training (Welleck et al., ICLR 2020) over
    a causal sliding context window while always exempting the true target and
    special control tokens.
    """
    batch_size, seq_len, vocab_size = logits.shape
    supervised = targets != -100
    if not supervised.any() or window <= 0:
        return logits.new_zeros(())

    safe_targets = targets.clamp(min=0, max=vocab_size - 1)
    neg_mask = torch.zeros(
        (batch_size, seq_len, vocab_size),
        dtype=torch.bool,
        device=logits.device,
    )
    max_offset = min(window, seq_len)
    for offset in range(max_offset):
        if offset == 0:
            prev_tokens = input_ids
            valid_slice = slice(None)
        else:
            prev_tokens = input_ids[:, :-offset]
            valid_slice = slice(offset, None)
        idx = prev_tokens.clamp(min=0, max=vocab_size - 1).unsqueeze(-1)
        neg_mask[:, valid_slice, :].scatter_(2, idx, True)

    # Never penalize predicting the ground-truth next token.
    neg_mask.scatter_(2, safe_targets.unsqueeze(-1), False)
    # Never penalize special structural tokens (e.g. <|eot|>).
    for special_id in SPECIAL_TO_ID.values():
        if 0 <= special_id < vocab_size:
            neg_mask[:, :, special_id] = False
    neg_mask &= supervised.unsqueeze(-1)

    probs = torch.nn.functional.softmax(logits.float(), dim=-1)
    # Clamp strictly away from 1.0 to keep log(1 - p) finite and smooth.
    one_minus_p = (1.0 - probs).clamp(min=1e-5)
    ul_terms = -torch.log(one_minus_p) * neg_mask.float()
    per_pos = ul_terms.sum(dim=-1) / neg_mask.float().sum(dim=-1).clamp(min=1.0)
    return per_pos[supervised].mean().to(logits.dtype)


def _compute_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr_ratio: float,
) -> float:
    if step <= warmup_steps:
        return peak_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.cpu_threads))
    precision = _select_precision(getattr(args, "precision", "auto"), device)
    amp_dtype = (
        torch.bfloat16
        if precision == "bf16"
        else torch.float16
        if precision == "fp16"
        else None
    )
    use_scaler = precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    system_prompt = getattr(args, "system_prompt", None) or DEFAULT_SYSTEM_PROMPT
    grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.1))
    label_smoothing = float(getattr(args, "label_smoothing", 0.0))
    sampling_mode = getattr(args, "sampling_mode", "balanced")
    context_loss_weight = float(getattr(args, "context_loss_weight", 0.0))
    unlikelihood_alpha = float(getattr(args, "unlikelihood_alpha", 0.0))
    unlikelihood_window = int(getattr(args, "unlikelihood_window", 24))
    max_minutes = float(getattr(args, "max_minutes", 0.0))
    objective = getattr(args, "objective", "sft")
    init_from = getattr(args, "init_from", None)
    tokenizer_extra_data = getattr(args, "tokenizer_extra_data", None)
    active_loss_mode = LM_LOSS_MODE if objective == "lm" else CURRENT_LOSS_MODE
    requested_arch = getattr(args, "architecture", "atlas_v2")

    if args.resume_from and init_from:
        raise ValueError("Use either --resume-from or --init-from, not both.")

    if objective == "lm":
        texts = load_pretrain_texts(args.data, limit=args.max_examples or None)
        label_name = "documents"
    else:
        texts = load_training_texts(
            args.data,
            limit=args.max_examples or None,
            system_prompt=system_prompt,
        )
        label_name = "conversations"
    dataset_fingerprint = fingerprint_texts(texts)
    train_texts, val_texts = split_texts(texts, args.val_fraction, args.seed)
    print(
        f"Loaded {len(texts):,} {label_name} "
        f"({len(train_texts):,} train / {len(val_texts):,} validation) "
        f"[objective={objective}]."
    )

    resume_payload: dict[str, Any] | None = None
    init_payload: dict[str, Any] | None = None
    objective_changed = False
    validation_changed = False
    previous_loss_mode: str | None = None
    previous_validation_mode: str | None = None
    previous_validation_fingerprint: str | None = None
    if args.resume_from:
        resume_dir = Path(args.resume_from)
        checkpoint_path = resume_dir / "atlas.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        resume_payload = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        if resume_payload.get("format_version") != 1:
            raise ValueError("Unsupported resume checkpoint format.")
        previous_loss_mode = resume_payload.get("loss_mode")
        if previous_loss_mode not in SUPPORTED_RESUME_LOSS_MODES:
            raise ValueError("This checkpoint uses an unsupported training objective.")
        objective_changed = previous_loss_mode != active_loss_mode
        previous_validation_mode = resume_payload.get("validation_mode")
        previous_validation_fingerprint = resume_payload.get("validation_fingerprint")
        validation_changed = previous_validation_mode != CURRENT_VALIDATION_MODE
        if resume_payload.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError(
                "The resume checkpoint was trained on different data. "
                "Use the exact same input corpus or start a new run."
            )
        tokenizer_payload = resume_payload.get("tokenizer")
        if not isinstance(tokenizer_payload, dict):
            raise ValueError("This checkpoint predates resumable Atlas training.")
        tokenizer = BPETokenizer.from_dict(tokenizer_payload)
        saved_arch = resume_payload.get("model_config", {}).get("architecture", "atlas_v1")
        if "architecture" not in resume_payload.get("model_config", {}):
            requested_arch = "atlas_v1"
        else:
            requested_arch = saved_arch
    elif init_from:
        init_dir = Path(init_from)
        checkpoint_path = init_dir / "atlas.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Init checkpoint not found: {checkpoint_path}")
        init_payload = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
        if init_payload.get("format_version") != 1:
            raise ValueError("Unsupported init checkpoint format.")
        tokenizer_payload = init_payload.get("tokenizer")
        if not isinstance(tokenizer_payload, dict):
            raise ValueError("Init checkpoint does not contain a tokenizer.")
        tokenizer = BPETokenizer.from_dict(tokenizer_payload)
        saved_arch = init_payload.get("model_config", {}).get("architecture", "atlas_v1")
        requested_arch = (
            "atlas_v1"
            if "architecture" not in init_payload.get("model_config", {})
            else saved_arch
        )
        print(
            f"Initializing weights and tokenizer from {checkpoint_path} "
            f"(stage step {int(init_payload.get('step', 0)):,}) for fresh {objective} stage."
        )
    else:
        fit_texts = list(train_texts)
        if tokenizer_extra_data:
            extra_texts = load_training_texts(
                tokenizer_extra_data,
                system_prompt=system_prompt,
            )
            fit_texts.extend(extra_texts)
            print(f"Including {len(extra_texts):,} extra texts when fitting tokenizer.")
        tokenizer = BPETokenizer(pretokenizer="v2").fit(
            fit_texts,
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            max_chars=args.tokenizer_max_chars,
        )
    print(
        f"Tokenizer vocabulary: {tokenizer.vocab_size:,} tokens "
        f"(pretokenizer={tokenizer.pretokenizer})."
    )

    if objective == "lm":
        train_data, train_assistant_mask, train_windows, train_groups = encode_pretrain_corpus(
            train_texts,
            tokenizer,
            args.block_size,
        )
        val_data, val_assistant_mask, val_windows, _ = encode_pretrain_corpus(
            val_texts,
            tokenizer,
            args.block_size,
        )
    else:
        train_data, train_assistant_mask, train_windows, train_groups = encode_training_corpus(
            train_texts,
            tokenizer,
            args.block_size,
            return_groups=True,
        )
        val_data, val_assistant_mask, val_windows = encode_training_corpus(
            val_texts,
            tokenizer,
            args.block_size,
        )
    if args.max_tokens:
        train_data = train_data[: args.max_tokens]
        train_assistant_mask = train_assistant_mask[: args.max_tokens]
        valid_mask = train_windows + args.block_size + 1 <= len(train_data)
        train_windows = train_windows[valid_mask]
        limit_idx = int(train_windows.numel())
        train_groups = [
            (lo, min(hi, limit_idx))
            for lo, hi in train_groups
            if lo < limit_idx
        ]
        validation_limit = max(args.block_size + 2, args.max_tokens // 50)
        val_data = val_data[:validation_limit]
        val_assistant_mask = val_assistant_mask[:validation_limit]
        val_windows = val_windows[val_windows + args.block_size + 1 <= len(val_data)]

    if len(train_data) <= args.block_size + 1:
        raise ValueError("The training corpus is too small for this block size.")
    if len(val_data) <= args.block_size + 1:
        raise ValueError("The validation corpus is too small. Add examples or reduce block size.")
    train_supervised = int(train_assistant_mask.sum().item())
    val_supervised = int(val_assistant_mask.sum().item())
    if train_supervised == 0 or val_supervised == 0:
        raise ValueError("Both splits must contain assistant response tokens.")
    if train_windows.numel() == 0 or val_windows.numel() == 0:
        raise ValueError(
            "Both splits need at least one assistant response window. "
            "Add longer conversations or reduce block size."
        )
    print(
        f"Encoded tokens: {len(train_data):,} train / {len(val_data):,} validation; "
        f"assistant targets: {train_supervised:,} train / {val_supervised:,} validation; "
        f"response windows: {train_windows.numel():,} train / {val_windows.numel():,} validation; "
        f"sampling={sampling_mode}."
    )
    validation_eval_windows = select_validation_windows(
        val_windows,
        args.batch_size,
        args.eval_steps,
        args.seed,
    )
    validation_fingerprint = fingerprint_validation_sample(
        val_texts,
        validation_eval_windows,
        args,
    )
    validation_changed = (
        validation_changed or previous_validation_fingerprint != validation_fingerprint
    )
    print(
        f"Fixed validation sample: {validation_eval_windows.numel():,} windows "
        f"({CURRENT_VALIDATION_MODE}, fingerprint {validation_fingerprint[:12]})."
    )

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
        architecture=requested_arch,
    )
    model = AtlasModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameter_groups(args.weight_decay),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
    )
    start_step = 0
    best_val_loss = float("inf")

    if resume_payload is not None:
        saved_config = ModelConfig(**resume_payload["model_config"])
        if saved_config != config:
            raise ValueError(
                "Model settings do not match the resume checkpoint. "
                "Keep vocabulary, block size, width, depth, heads, architecture "
                "and dropout unchanged."
            )
        model.load_state_dict(resume_payload["model_state"])
        if "optimizer_state" not in resume_payload:
            raise ValueError("Resume checkpoint does not contain optimizer state.")
        try:
            optimizer.load_state_dict(resume_payload["optimizer_state"])
        except ValueError:
            # Older checkpoints used a single AdamW parameter group; rebuild cleanly.
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.95),
            )
            optimizer.load_state_dict(resume_payload["optimizer_state"])
        start_step = int(resume_payload.get("step", 0))
        best_val_loss = float(resume_payload.get("best_val_loss", float("inf")))
        if objective_changed or validation_changed:
            best_val_loss = float("inf")
        _restore_rng_state(resume_payload)
        if start_step >= args.steps:
            raise ValueError(
                f"Checkpoint is already at step {start_step}; target is {args.steps}."
            )
        print(f"Resuming from step {start_step:,}.")
    elif init_payload is not None:
        saved_config = ModelConfig(**init_payload["model_config"])
        if (
            saved_config.vocab_size != config.vocab_size
            or saved_config.block_size != config.block_size
            or saved_config.n_embd != config.n_embd
            or saved_config.n_layer != config.n_layer
            or saved_config.n_head != config.n_head
            or saved_config.architecture != config.architecture
        ):
            raise ValueError(
                "Model settings do not match the --init-from checkpoint. "
                f"Saved={saved_config}, requested={config}."
            )
        model.load_state_dict(init_payload["model_state"])
        print("Loaded pretrained weights with fresh optimizer for fine-tuning.")

    parameter_count = model.count_parameters()
    non_emb_params = model.count_parameters(non_embedding=True)
    effective_batch = args.batch_size * grad_accum_steps
    print(
        f"Atlas ({config.architecture}) parameters: {parameter_count:,} "
        f"({non_emb_params:,} non-embedding) on {device} [{precision}], "
        f"effective batch={effective_batch}. Starting at step {start_step:,}."
    )

    pad_id = SPECIAL_TO_ID["<|pad|>"]

    def get_batch(
        source: torch.Tensor,
        assistant_mask: torch.Tensor,
        valid_starts: torch.Tensor,
        selected_starts: torch.Tensor | None = None,
        groups: list[tuple[int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if selected_starts is None:
            selected = sample_window_starts(
                valid_starts,
                args.batch_size,
                conversation_groups=groups,
                sampling_mode=sampling_mode,
            )
        else:
            if selected_starts.numel() == 0:
                raise RuntimeError("An explicit batch must contain at least one window.")
            selected = selected_starts
        starts = selected.tolist()
        x = torch.stack([source[start : start + args.block_size] for start in starts])
        raw_y = torch.stack(
            [source[start + 1 : start + args.block_size + 1] for start in starts]
        )
        target_mask = torch.stack(
            [assistant_mask[start + 1 : start + args.block_size + 1] for start in starts]
        )
        if not target_mask.any():
            raise RuntimeError("A sampled response-aligned window has no assistant targets.")
        y_assistant = raw_y.masked_fill(~target_mask, -100)
        y_all = raw_y.masked_fill(raw_y == pad_id, -100)
        return x.to(device), y_assistant.to(device), y_all.to(device)

    def autocast_ctx():
        if amp_dtype is not None:
            return torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        return nullcontext()

    def estimate_loss() -> float:
        model.eval()
        weighted_loss = 0.0
        supervised_tokens = 0
        with torch.inference_mode():
            for offset in range(0, validation_eval_windows.numel(), args.batch_size):
                batch_starts = validation_eval_windows[offset : offset + args.batch_size]
                xb, yb, _ = get_batch(
                    val_data,
                    val_assistant_mask,
                    val_windows,
                    selected_starts=batch_starts,
                )
                with autocast_ctx():
                    _, loss = model(xb, yb)
                assert loss is not None
                batch_token_count = int((yb != -100).sum().item())
                weighted_loss += float(loss.item()) * batch_token_count
                supervised_tokens += batch_token_count
        model.train()
        if supervised_tokens == 0:
            raise RuntimeError("The fixed validation sample contains no assistant targets.")
        return weighted_loss / supervised_tokens

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "training_metrics.jsonl"
    if (objective_changed or validation_changed) and metrics_path.exists():
        if objective_changed:
            archive_label = str(previous_loss_mode)
        else:
            previous_fingerprint = (
                previous_validation_fingerprint[:12]
                if previous_validation_fingerprint
                else "unversioned"
            )
            archive_label = (
                f"{previous_validation_mode or 'unversioned'}_{previous_fingerprint}"
            )
        previous_metrics = output / f"training_metrics_{archive_label}.jsonl"
        suffix = 1
        while previous_metrics.exists():
            previous_metrics = output / f"training_metrics_{archive_label}_{suffix}.jsonl"
            suffix += 1
        metrics_path.replace(previous_metrics)

    best_checkpoint_path = output / "best" / "atlas.pt"
    if resume_payload is not None and not best_checkpoint_path.is_file():
        save_checkpoint(
            output / "best",
            model,
            tokenizer,
            start_step,
            optimizer,
            dataset_fingerprint,
            validation_fingerprint,
            best_val_loss,
            args,
            system_prompt=system_prompt,
            loss_mode=active_loss_mode,
        )

    if (
        resume_payload is not None
        and not objective_changed
        and not validation_changed
        and not metrics_path.exists()
        and math.isfinite(best_val_loss)
    ):
        baseline = {
            "step": start_step,
            "train_loss": best_val_loss,
            "validation_loss": best_val_loss,
            "learning_rate": 0.0,
            "loss_mode": active_loss_mode,
            "validation_mode": CURRENT_VALIDATION_MODE,
            "validation_fingerprint": validation_fingerprint,
            "resumed_baseline": True,
        }
        metrics_path.write_text(json.dumps(baseline) + "\n", encoding="utf-8")

    recent_losses: deque[float] = deque(maxlen=100)
    warmup_steps = max(1, min(args.steps // 20, 1000))
    run_start = time.perf_counter()
    tokens_processed = 0
    deadline = run_start + max_minutes * 60.0 if max_minutes > 0.0 else None
    stopped_early = False

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        learning_rate = _compute_lr(
            step, args.steps, warmup_steps, args.learning_rate, min_lr_ratio
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum_steps):
            xb, yb, y_all = get_batch(
                train_data,
                train_assistant_mask,
                train_windows,
                groups=train_groups,
            )
            tokens_processed += int(xb.numel())
            with autocast_ctx():
                if context_loss_weight > 0.0 or unlikelihood_alpha > 0.0:
                    logits, assistant_loss = model(
                        xb, yb, label_smoothing=label_smoothing
                    )
                    assert assistant_loss is not None
                    loss = assistant_loss
                    if context_loss_weight > 0.0:
                        ctx_loss = torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            y_all.reshape(-1),
                            ignore_index=-100,
                            label_smoothing=label_smoothing,
                        )
                        loss = loss + context_loss_weight * ctx_loss
                    if unlikelihood_alpha > 0.0:
                        ul_loss = compute_unlikelihood_loss(
                            logits, xb, yb, window=unlikelihood_window
                        )
                        loss = loss + unlikelihood_alpha * ul_loss
                else:
                    _, loss = model(xb, yb, label_smoothing=label_smoothing)
                assert loss is not None
                scaled_loss = loss / grad_accum_steps
            scaler.scale(scaled_loss).backward()
            step_loss += float(loss.item()) / grad_accum_steps

        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        recent_losses.append(step_loss)

        hit_deadline = deadline is not None and time.perf_counter() >= deadline
        should_evaluate = (
            step == start_step + 1
            or step % args.eval_every == 0
            or step == args.steps
            or hit_deadline
        )
        if should_evaluate:
            train_loss = sum(recent_losses) / len(recent_losses)
            validation_loss = estimate_loss()
            elapsed = max(time.perf_counter() - run_start, 1e-6)
            tok_per_sec = tokens_processed / elapsed
            record = {
                "step": step,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "learning_rate": learning_rate,
                "tokens_per_sec": round(tok_per_sec, 1),
                "architecture": config.architecture,
                "loss_mode": active_loss_mode,
                "validation_mode": CURRENT_VALIDATION_MODE,
                "validation_fingerprint": validation_fingerprint,
                "train_assistant_token_fraction": train_supervised / len(train_data),
                "validation_assistant_token_fraction": val_supervised / len(val_data),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                f"step {step:>7}/{args.steps} | "
                f"train {train_loss:.4f} | val {validation_loss:.4f} | "
                f"lr {learning_rate:.2e} | {tok_per_sec:,.0f} tok/s"
            )
            if validation_loss < best_val_loss:
                best_val_loss = validation_loss
                save_checkpoint(
                    output / "best",
                    model,
                    tokenizer,
                    step,
                    optimizer,
                    dataset_fingerprint,
                    validation_fingerprint,
                    best_val_loss,
                    args,
                    system_prompt=system_prompt,
                    loss_mode=active_loss_mode,
                )

        if step % args.save_every == 0 or step == args.steps or hit_deadline:
            save_checkpoint(
                output,
                model,
                tokenizer,
                step,
                optimizer,
                dataset_fingerprint,
                validation_fingerprint,
                best_val_loss,
                args,
                system_prompt=system_prompt,
                loss_mode=active_loss_mode,
            )
            print(f"Saved resumable checkpoint at step {step:,}.")
        if hit_deadline:
            print(
                f"Reached --max-minutes ({max_minutes:g}) at step {step:,}; "
                "stopping cleanly with checkpoints saved."
            )
            stopped_early = True
            break

    if stopped_early:
        print("Resume this run later with --resume-from to reach the full step target.")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Atlas from random initialization.")
    parser.add_argument("--data", required=True, help="JSONL, JSON conversations or text corpus.")
    parser.add_argument("--output", default="checkpoints/atlas")
    parser.add_argument(
        "--resume-from",
        default=None,
        help="resume from an Atlas checkpoint folder",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="initialize weights and tokenizer from a pretrained checkpoint for a fresh stage",
    )
    parser.add_argument(
        "--objective",
        choices=["sft", "lm"],
        default="sft",
        help="sft supervises assistant turns; lm supervises all non-pad pretraining tokens",
    )
    parser.add_argument(
        "--tokenizer-extra-data",
        default=None,
        help="optional extra JSONL corpus included when fitting a fresh tokenizer",
    )
    parser.add_argument(
        "--architecture",
        choices=list(SUPPORTED_ARCHITECTURES),
        default="atlas_v2",
        help="Transformer architecture (atlas_v2 uses RoPE + RMSNorm + SwiGLU)",
    )
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--tokenizer-max-chars", type=int, default=1_000_000)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--n-embd", type=int, default=192)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--context-loss-weight",
        type=float,
        default=0.0,
        help="optional weight for auxiliary full-sequence language-modeling loss",
    )
    parser.add_argument(
        "--unlikelihood-alpha",
        type=float,
        default=0.0,
        help="weight for token-level unlikelihood loss penalizing recent repetition",
    )
    parser.add_argument(
        "--unlikelihood-window",
        type=int,
        default=24,
        help="number of preceding tokens inspected by unlikelihood loss",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="gracefully save and stop after this many wall-clock minutes (0 disables)",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=["balanced", "uniform"],
        default="balanced",
        help="balanced samples conversations equally; uniform weights by window count",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "fp32", "bf16", "fp16"],
        default="auto",
    )
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.steps < 1 or args.batch_size < 1 or args.grad_accum_steps < 1:
        raise SystemExit("--steps, --batch-size and --grad-accum-steps must be positive.")
    if args.eval_every < 1 or args.eval_steps < 1 or args.save_every < 1:
        raise SystemExit("--eval-every, --eval-steps and --save-every must be positive.")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise SystemExit("--min-lr-ratio must be between 0 and 1.")
    if not 0.0 <= args.label_smoothing < 1.0:
        raise SystemExit("--label-smoothing must be in [0, 1).")
    if args.context_loss_weight < 0.0:
        raise SystemExit("--context-loss-weight must be non-negative.")
    if args.unlikelihood_alpha < 0.0 or args.unlikelihood_window < 1:
        raise SystemExit("--unlikelihood-alpha must be >= 0 and --unlikelihood-window >= 1.")
    if args.max_minutes < 0.0:
        raise SystemExit("--max-minutes must be non-negative.")
    train(args)


if __name__ == "__main__":
    main()
