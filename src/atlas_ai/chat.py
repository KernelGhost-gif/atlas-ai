"""Load a trained checkpoint and run the Atlas agent in a terminal."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

import torch

from atlas_ai.agent import AtlasAgent
from atlas_ai.coding import CodeWorkspace
from atlas_ai.data import DEFAULT_SYSTEM_PROMPT
from atlas_ai.knowledge import KnowledgeBase
from atlas_ai.model import AtlasModel, ModelConfig
from atlas_ai.tables import TableCatalog
from atlas_ai.tokenizer import SPECIAL_TO_ID, SPECIAL_TOKENS, BPETokenizer
from atlas_ai.train import select_device


def load_checkpoint(
    path: str | Path,
    device_name: str = "auto",
) -> tuple[AtlasModel, BPETokenizer, torch.device, int]:
    directory = Path(path)
    checkpoint_path = directory / "atlas.pt"
    tokenizer_path = directory / "tokenizer.json"
    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"{directory} must contain atlas.pt and tokenizer.json. Train Atlas first."
        )

    device = select_device(device_name)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported Atlas checkpoint format.")
    config = ModelConfig(**checkpoint["model_config"])
    tokenizer_payload = checkpoint.get("tokenizer")
    if isinstance(tokenizer_payload, dict):
        tokenizer = BPETokenizer.from_dict(tokenizer_payload)
    else:
        tokenizer = BPETokenizer.from_dict(
            json.loads(tokenizer_path.read_text(encoding="utf-8"))
        )
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint and tokenizer vocabulary sizes do not match.")
    model = AtlasModel(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, tokenizer, device, int(checkpoint.get("step", 0))


def make_prompt(history: list[dict[str, str]]) -> str:
    system_messages = [
        message.get("content", "").strip()
        for message in history
        if message.get("role") == "system" and message.get("content", "").strip()
    ]
    system_prompt = "\n".join(system_messages) if system_messages else DEFAULT_SYSTEM_PROMPT
    parts = [SPECIAL_TOKENS[1], system_prompt, "\n"]
    for message in history:
        role = message.get("role")
        if role == "system":
            continue
        if role not in {"user", "assistant"}:
            continue
        marker = SPECIAL_TOKENS[2] if role == "user" else SPECIAL_TOKENS[3]
        parts.extend((marker, message.get("content", "").strip(), "\n"))
    parts.append(SPECIAL_TOKENS[3])
    return "".join(parts)


def _truncate_user_tokens(
    token_ids: list[int],
    token_budget: int,
    tokenizer: BPETokenizer,
) -> str:
    """Keep both message edges using complete words and exact token budgets."""
    full_text = tokenizer.decode(token_ids)
    if len(token_ids) <= token_budget:
        return full_text
    if token_budget <= 0:
        return ""

    marker = "\n…\n"
    content_budget = token_budget - len(tokenizer.encode(marker))
    if content_budget < 2:
        return tokenizer.decode(token_ids[-token_budget:])

    words = list(re.finditer(r"\S+", full_text))
    if len(words) < 2:
        return tokenizer.decode(token_ids[-token_budget:])

    # Keep a compact opening anchor; reserve most tokens for the final question.
    head_budget = max(1, content_budget // 8)
    head_budget = max(
        head_budget,
        min(len(tokenizer.encode(words[0].group())), content_budget - 1),
    )
    tail_budget = max(1, content_budget - head_budget)

    head_end = 0
    for word in words:
        candidate = full_text[: word.end()].strip()
        if len(tokenizer.encode(candidate)) > head_budget:
            break
        head_end = word.end()

    tail_start = len(full_text)
    for word in reversed(words):
        candidate = full_text[word.start() :].strip()
        if len(tokenizer.encode(candidate)) > tail_budget:
            break
        tail_start = word.start()

    head = full_text[:head_end].rstrip()
    tail = full_text[tail_start:].lstrip()
    if not head or not tail:
        return tokenizer.decode(token_ids[-token_budget:])
    return head + marker + tail


def _fit_prompt_history(
    history: list[dict[str, str]],
    tokenizer: BPETokenizer,
    block_size: int,
) -> list[int]:
    """Preserve the instruction and newest question under a strict token budget."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2.")

    system_messages = [
        dict(message)
        for message in history
        if message.get("role") == "system"
    ]
    conversation = [
        dict(message)
        for message in history
        if message.get("role") in {"user", "assistant"}
    ]

    def encode_current() -> list[int]:
        return tokenizer.encode(make_prompt(system_messages + conversation))

    prompt_ids = encode_current()
    while len(prompt_ids) > block_size and len(conversation) > 2:
        conversation = conversation[2:]
        prompt_ids = encode_current()

    if len(prompt_ids) <= block_size:
        return prompt_ids

    # At this point the newest user turn is more valuable than old assistant turns.
    if conversation:
        conversation = conversation[-1:]
    else:
        conversation = [{"role": "user", "content": ""}]

    system_text = (
        system_messages[-1].get("content", "")
        if system_messages
        else DEFAULT_SYSTEM_PROMPT
    )
    user_text = conversation[-1].get("content", "")
    system_tokens = tokenizer.encode(system_text)
    user_tokens = tokenizer.encode(user_text)

    # Measure the framing cost with empty message bodies before allocating content.
    skeleton = tokenizer.encode(
        f"{SPECIAL_TOKENS[1]}\n{SPECIAL_TOKENS[2]}\n{SPECIAL_TOKENS[3]}"
    )
    content_budget = max(1, block_size - len(skeleton))
    # Keep a minimum system instruction while prioritizing the current request.
    system_budget = min(len(system_tokens), max(8, content_budget // 6))
    user_budget = max(1, content_budget - system_budget)

    if system_messages:
        system_messages = [dict(system_messages[-1])]
        system_messages[0]["content"] = tokenizer.decode(system_tokens[:system_budget])
    else:
        system_messages = [
            {
                "role": "system",
                "content": tokenizer.decode(system_tokens[:system_budget]),
            }
        ]
    conversation[-1]["content"] = _truncate_user_tokens(
        user_tokens,
        user_budget,
        tokenizer,
    )

    prompt_ids = encode_current()
    # Re-encoding the omission marker can change token boundaries. Reduce the
    # user budget until the complete framed prompt fits without slicing its end.
    while len(prompt_ids) > block_size and user_budget > 1:
        user_budget -= 1
        conversation[-1]["content"] = _truncate_user_tokens(
            user_tokens,
            user_budget,
            tokenizer,
        )
        prompt_ids = encode_current()

    while len(prompt_ids) > block_size and system_budget > 1:
        system_budget -= 1
        system_messages[-1]["content"] = tokenizer.decode(system_tokens[:system_budget])
        prompt_ids = encode_current()

    return prompt_ids[:block_size]


def reply(
    model: AtlasModel,
    tokenizer: BPETokenizer,
    device: torch.device,
    history: list[dict[str, str]],
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    prompt_ids = _fit_prompt_history(
        history,
        tokenizer,
        model.config.block_size,
    )
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    stop_ids = [
        tokenizer.eot_id,
        SPECIAL_TO_ID["<|user|>"],
        SPECIAL_TO_ID["<|system|>"],
    ]
    output = model.generate(
        input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        stop_token_ids=stop_ids,
        suppress_token_ids=[
            SPECIAL_TO_ID["<|pad|>"],
            SPECIAL_TO_ID["<|assistant|>"],
        ],
    )
    return tokenizer.decode(output[0].tolist()).strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a trained Atlas checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/atlas")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--prompt", help="send one prompt and exit instead of opening chat")
    parser.add_argument(
        "--knowledge-index",
        help="optional index built with atlas-index for grounded local document search",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="display the task plan and tool verification trace",
    )
    parser.add_argument(
        "--tables-dir",
        help="optional directory containing CSV files for deterministic analysis",
    )
    parser.add_argument(
        "--workspace",
        help="optional root directory where explicitly requested code files may be saved",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model_cache: tuple[AtlasModel, BPETokenizer, torch.device, int] | None = None
    knowledge_base = (
        KnowledgeBase.load(args.knowledge_index) if args.knowledge_index else None
    )
    table_catalog = (
        TableCatalog.from_directory(args.tables_dir) if args.tables_dir else None
    )

    def generate(history: list[dict[str, str]]) -> str:
        nonlocal model_cache
        if model_cache is None:
            model_cache = load_checkpoint(args.checkpoint, args.device)
            model, _, device, step = model_cache
            print(f"Loaded neural model on {device} (training step {step}).")
        model, tokenizer, device, _ = model_cache
        return reply(
            model,
            tokenizer,
            device,
            history,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.top_p,
            args.repetition_penalty,
        )

    coding_workspace = CodeWorkspace(args.workspace) if args.workspace else None
    agent = AtlasAgent(
        generate,
        knowledge_base,
        table_catalog,
        coding_workspace=coding_workspace,
    )
    history: list[dict[str, str]] = []

    def display_result(result) -> None:
        if args.show_trace and result.plan is not None:
            print(f"[plan: {result.plan.strategy}] {result.plan.goal}")
            for step in result.trace:
                print(
                    f"  {step.step_id} | {step.tool_name} | "
                    f"{step.status} | {step.detail}"
                )

    def handle_prompt(text: str):
        history.append({"role": "user", "content": text})
        try:
            result = agent.respond(text, history)
        except Exception:
            history.pop()
            raise
        history.append({"role": "assistant", "content": result.answer})
        return result

    if args.prompt:
        result = handle_prompt(args.prompt)
        display_result(result)
        if result.tool_name:
            print(f"[tool: {result.tool_name}]")
        print(result.answer)
        return

    if knowledge_base is not None:
        print(f"Loaded local knowledge index ({len(knowledge_base.chunks):,} chunks).")
    if table_catalog is not None:
        print(f"Loaded local CSV catalogue ({len(table_catalog.tables):,} table(s)).")
    if coding_workspace is not None:
        print(f"Code workspace enabled at {coding_workspace.root}.")
    print(
        "Atlas agent ready. Calculator is enabled; the neural model loads only "
        "when a question needs it. Type /reset to clear context or /exit to quit.\n"
    )
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not text:
            continue
        if text.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if text.lower() == "/reset":
            history.clear()
            print("Conversation cleared.\n")
            continue

        result = handle_prompt(text)
        display_result(result)
        label = f" [tool: {result.tool_name}]" if result.tool_name else ""
        print(f"Atlas{label}: {result.answer}\n")


if __name__ == "__main__":
    main()
