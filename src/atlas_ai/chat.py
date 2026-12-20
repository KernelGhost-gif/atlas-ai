"""Load a trained checkpoint and run the Atlas agent in a terminal."""

from __future__ import annotations

import argparse
import codecs
import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from atlas_ai.agent import AtlasAgent
from atlas_ai.coding import CodeWorkspace
from atlas_ai.data import DEFAULT_SYSTEM_PROMPT
from atlas_ai.knowledge import KnowledgeBase
from atlas_ai.model import AtlasModel, ModelConfig
from atlas_ai.speech import SUPPORTED_BACKENDS as SPEECH_BACKENDS
from atlas_ai.speech import SpeechEngine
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


def make_prompt(
    history: list[dict[str, str]],
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    system_messages = [
        message.get("content", "").strip()
        for message in history
        if message.get("role") == "system" and message.get("content", "").strip()
    ]
    system_prompt = "\n".join(system_messages) if system_messages else default_system_prompt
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
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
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
        return tokenizer.encode(
            make_prompt(system_messages + conversation, default_system_prompt)
        )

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
        else default_system_prompt
    )
    user_text = conversation[-1].get("content", "")
    system_tokens = tokenizer.encode(system_text)
    user_tokens = tokenizer.encode(user_text)

    # Measure the framing cost with empty message bodies before allocating content.
    skeleton = tokenizer.encode(
        f"{SPECIAL_TOKENS[1]}\n{SPECIAL_TOKENS[2]}\n{SPECIAL_TOKENS[3]}"
    )
    content_budget = max(1, block_size - len(skeleton))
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
    temperature: float = 0.65,
    top_k: int = 40,
    top_p: float = 0.9,
    min_p: float = 0.06,
    repetition_penalty: float = 1.05,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    no_repeat_ngram_size: int = 4,
    dry_multiplier: float = 0.8,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_penalty_last_n: int = 128,
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    on_token: Callable[[str], None] | None = None,
) -> str:
    prompt_ids = _fit_prompt_history(
        history,
        tokenizer,
        model.config.block_size,
        default_system_prompt=default_system_prompt,
    )
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    stop_ids = [
        tokenizer.eot_id,
        SPECIAL_TO_ID["<|user|>"],
        SPECIAL_TO_ID["<|system|>"],
    ]
    stop_set = set(stop_ids)
    suppress_ids = [
        SPECIAL_TO_ID["<|pad|>"],
        SPECIAL_TO_ID["<|assistant|>"],
    ]

    token_ids: list[int] = []
    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    special_ids = set(SPECIAL_TO_ID.values())

    for next_token in model.generate_stream(
        input_tensor,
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
        stop_token_ids=stop_ids,
        suppress_token_ids=suppress_ids,
    ):
        token_id = int(next_token.item())
        if token_id in stop_set:
            break
        token_ids.append(token_id)
        if on_token is not None and token_id not in special_ids:
            if 0 <= token_id < len(tokenizer._token_bytes):
                chunk = utf8_decoder.decode(tokenizer._token_bytes[token_id], final=False)
                if chunk:
                    on_token(chunk)

    if on_token is not None:
        tail = utf8_decoder.decode(b"", final=True)
        if tail:
            on_token(tail)

    return tokenizer.decode(token_ids).strip()


def _save_transcript(path_str: str, history: list[dict[str, str]]) -> Path:
    destination = Path(path_str).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".md":
        lines = ["# Atlas conversation transcript", ""]
        for message in history:
            role = message.get("role", "unknown").title()
            lines.extend([f"**{role}:** {message.get('content', '').strip()}", ""])
        destination.write_text("\n".join(lines), encoding="utf-8")
    else:
        with destination.open("w", encoding="utf-8") as handle:
            for message in history:
                handle.write(json.dumps(message, ensure_ascii=False) + "\n")
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a trained Atlas checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/atlas")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--min-p", type=float, default=0.06)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument(
        "--dry-multiplier",
        type=float,
        default=0.8,
        help="DRY suffix-repetition penalty strength (0 disables)",
    )
    parser.add_argument("--dry-base", type=float, default=1.75)
    parser.add_argument("--dry-allowed-length", type=int, default=2)
    parser.add_argument("--dry-penalty-last-n", type=int, default=128)
    parser.add_argument(
        "--no-repeat-ngram",
        type=int,
        default=4,
        help="block exact repeating n-grams of this length (0 disables)",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="override the system instruction sent to the model",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="stream tokens as they are generated by the neural model",
    )
    parser.add_argument(
        "--speak",
        action="store_true",
        help="speak Atlas replies aloud using an offline OS text-to-speech engine",
    )
    parser.add_argument(
        "--voice-rate",
        type=int,
        default=0,
        help="speech rate adjustment from -10 (slower) to +10 (faster)",
    )
    parser.add_argument(
        "--tts-backend",
        choices=list(SPEECH_BACKENDS),
        default="auto",
        help="offline text-to-speech backend to use when --speak is enabled",
    )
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
    speech = SpeechEngine(backend=args.tts_backend, rate=args.voice_rate)
    speak_enabled = bool(args.speak)
    stream_enabled = bool(args.stream)
    temperature = float(args.temperature)
    system_prompt = args.system_prompt or DEFAULT_SYSTEM_PROMPT
    streamed_this_turn = False

    if speak_enabled and not speech.available:
        print(
            "Note: --speak was requested, but no offline TTS backend is available "
            f"({speech.describe()}).",
            file=sys.stderr,
        )

    def ensure_model() -> tuple[AtlasModel, BPETokenizer, torch.device, int]:
        nonlocal model_cache
        if model_cache is None:
            model_cache = load_checkpoint(args.checkpoint, args.device)
            model, _, device, step = model_cache
            print(
                f"Loaded {model.config.architecture} model on {device} "
                f"({model.count_parameters():,} params, step {step:,})."
            )
        return model_cache

    def generate(history: list[dict[str, str]]) -> str:
        nonlocal streamed_this_turn
        model, tokenizer, device, _ = ensure_model()
        token_cb: Callable[[str], None] | None = None
        if stream_enabled and not args.prompt:
            streamed_this_turn = True
            print("Atlas: ", end="", flush=True)

            def _emit(chunk: str) -> None:
                print(chunk, end="", flush=True)

            token_cb = _emit
        elif stream_enabled and args.prompt:
            streamed_this_turn = True

            def _emit_single(chunk: str) -> None:
                print(chunk, end="", flush=True)

            token_cb = _emit_single

        text = reply(
            model,
            tokenizer,
            device,
            history,
            args.max_new_tokens,
            temperature,
            args.top_k,
            args.top_p,
            args.min_p,
            args.repetition_penalty,
            args.frequency_penalty,
            args.presence_penalty,
            args.no_repeat_ngram,
            args.dry_multiplier,
            args.dry_base,
            args.dry_allowed_length,
            args.dry_penalty_last_n,
            default_system_prompt=system_prompt,
            on_token=token_cb,
        )
        if token_cb is not None:
            print()
        return text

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
        nonlocal streamed_this_turn
        streamed_this_turn = False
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
        if not streamed_this_turn:
            print(result.answer)
        elif result.tool_name and result.answer.strip():
            # Only print tool wrapper details that were not already streamed.
            lines = result.answer.splitlines()
            if len(lines) > 1 and any(
                marker in result.answer
                for marker in ("Sources:", "Saved generated code", "No file was written")
            ):
                print(result.answer)
        if speak_enabled:
            speech.speak(result.answer)
        return

    if knowledge_base is not None:
        print(f"Loaded local knowledge index ({len(knowledge_base.chunks):,} chunks).")
    if table_catalog is not None:
        print(f"Loaded local CSV catalogue ({len(table_catalog.tables):,} table(s)).")
    if coding_workspace is not None:
        print(f"Code workspace enabled at {coding_workspace.root}.")
    if speak_enabled and speech.available:
        print(f"Voice output enabled via {speech.describe()}.")
    print(
        "Atlas agent ready. Calculator is enabled; the neural model loads only "
        "when a question needs it. Type /help for commands or /exit to quit.\n"
    )
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not text:
            continue
        lower = text.lower()
        if lower in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if lower == "/help":
            print(
                "Commands:\n"
                "  /speak on|off   Toggle offline voice output\n"
                "  /stream on|off  Toggle token-by-token streaming\n"
                "  /temp <value>   Set sampling temperature (0 for greedy)\n"
                "  /info           Show model and runtime settings\n"
                "  /save <file>    Save transcript (.md or .jsonl)\n"
                "  /reset          Clear conversation history\n"
                "  /exit           Quit Atlas\n"
            )
            continue
        if lower == "/reset":
            history.clear()
            print("Conversation cleared.\n")
            continue
        if lower.startswith("/speak"):
            parts = text.split()
            if len(parts) == 2 and parts[1].lower() in {"on", "off"}:
                speak_enabled = parts[1].lower() == "on"
            else:
                speak_enabled = not speak_enabled
            status = "on" if speak_enabled else "off"
            print(f"Voice output is now {status} ({speech.describe()}).\n")
            continue
        if lower.startswith("/stream"):
            parts = text.split()
            if len(parts) == 2 and parts[1].lower() in {"on", "off"}:
                stream_enabled = parts[1].lower() == "on"
            else:
                stream_enabled = not stream_enabled
            print(f"Streaming is now {'on' if stream_enabled else 'off'}.\n")
            continue
        if lower.startswith("/temp"):
            parts = text.split()
            if len(parts) != 2:
                print(f"Current temperature: {temperature:g}\n")
                continue
            try:
                new_temp = float(parts[1])
                if new_temp < 0:
                    raise ValueError
            except ValueError:
                print("Usage: /temp <non-negative number>\n")
                continue
            temperature = new_temp
            print(f"Temperature set to {temperature:g}.\n")
            continue
        if lower == "/info":
            if model_cache is None:
                print("Neural model: not loaded yet")
            else:
                model, tokenizer, device, step = model_cache
                print(
                    f"Model: {model.config.architecture} | "
                    f"{model.count_parameters():,} params | "
                    f"L{model.config.n_layer}/H{model.config.n_head}/D{model.config.n_embd} | "
                    f"block={model.config.block_size} | vocab={tokenizer.vocab_size} | "
                    f"step={step:,} | device={device}"
                )
            print(
                f"Decoding: temp={temperature:g}, top_k={args.top_k}, top_p={args.top_p}, "
                f"min_p={args.min_p}, rep={args.repetition_penalty}, "
                f"dry={args.dry_multiplier}, no_repeat_ngram={args.no_repeat_ngram}"
            )
            print(
                f"Streaming: {'on' if stream_enabled else 'off'} | "
                f"Speech: {'on' if speak_enabled else 'off'} ({speech.describe()})\n"
            )
            continue
        if lower.startswith("/save"):
            parts = text.split(maxsplit=1)
            if len(parts) != 2:
                print("Usage: /save <path.md|path.jsonl>\n")
                continue
            saved_path = _save_transcript(parts[1], history)
            print(f"Saved conversation to {saved_path}.\n")
            continue

        result = handle_prompt(text)
        display_result(result)
        if not streamed_this_turn:
            label = f" [tool: {result.tool_name}]" if result.tool_name else ""
            print(f"Atlas{label}: {result.answer}\n")
        else:
            if result.tool_name:
                print(f"[tool: {result.tool_name}]")
            print()
        if speak_enabled:
            speech.speak(result.answer)


if __name__ == "__main__":
    main()
