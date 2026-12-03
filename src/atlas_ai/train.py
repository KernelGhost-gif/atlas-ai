"""Train Atlas from random initialization using next-token prediction."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path

import torch

from atlas_ai.data import load_training_texts
from atlas_ai.model import AtlasModel, ModelConfig
from atlas_ai.tokenizer import BPETokenizer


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


def save_checkpoint(
    output: Path,
    model: AtlasModel,
    tokenizer: BPETokenizer,
    step: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_config": model.config.__dict__,
        "model_state": model.state_dict(),
        "step": step,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, output / "atlas.pt")
    (output / "tokenizer.json").write_text(
        json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.cpu_threads))

    texts = load_training_texts(args.data, limit=args.max_examples or None)
    print(f"Loaded {len(texts):,} training examples.")
    tokenizer = BPETokenizer().fit(
        texts,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        max_chars=args.tokenizer_max_chars,
    )
    print(f"Learned tokenizer vocabulary: {tokenizer.vocab_size:,} tokens.")

    token_stream: list[int] = []
    for text in texts:
        token_stream.extend(tokenizer.encode(text))
    if args.max_tokens:
        token_stream = token_stream[: args.max_tokens]
    if len(token_stream) < 2 * (args.block_size + 1):
        raise ValueError(
            "The encoded corpus is too small for this block size. Add data "
            "or reduce --block-size."
        )

    data = torch.tensor(token_stream, dtype=torch.long)
    split = min(
        max(args.block_size + 1, int(len(data) * 0.98)),
        len(data) - args.block_size - 1,
    )
    train_data, val_data = data[:split], data[split:]

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
    )
    model = AtlasModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Initialized {parameter_count:,} parameters from random weights on {device}. "
        "No pretrained checkpoint is loaded."
    )

    def get_batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(source) - args.block_size - 1
        starts = torch.randint(max_start + 1, (args.batch_size,))
        x = torch.stack(
            [source[int(start) : int(start) + args.block_size] for start in starts]
        )
        y = torch.stack(
            [
                source[int(start) + 1 : int(start) + args.block_size + 1]
                for start in starts
            ]
        )
        return x.to(device), y.to(device)

    def estimate_loss() -> float:
        model.eval()
        values = []
        with torch.inference_mode():
            for _ in range(4):
                xb, yb = get_batch(val_data)
                _, loss = model(xb, yb)
                assert loss is not None
                values.append(float(loss.item()))
        model.train()
        return sum(values) / len(values)

    model.train()
    warmup_steps = max(1, args.steps // 20)
    for step in range(1, args.steps + 1):
        if step <= warmup_steps:
            learning_rate = args.learning_rate * step / warmup_steps
        else:
            progress = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            learning_rate = args.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            validation_loss = estimate_loss()
            print(
                f"step {step:>6}/{args.steps} | train loss {loss.item():.4f} | "
                f"val loss {validation_loss:.4f} | lr {learning_rate:.2e}"
            )

    output = Path(args.output)
    save_checkpoint(output, model, tokenizer, args.steps, optimizer)
    print(f"Saved Atlas checkpoint to {output.resolve()}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Atlas from random initialization.")
    parser.add_argument("--data", required=True, help="JSONL, JSON conversations or text corpus.")
    parser.add_argument("--output", default="checkpoints/atlas")
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--tokenizer-max-chars", type=int, default=200_000)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=3)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.steps < 1 or args.batch_size < 1:
        raise SystemExit("--steps and --batch-size must be positive.")
    train(args)


if __name__ == "__main__":
    main()
