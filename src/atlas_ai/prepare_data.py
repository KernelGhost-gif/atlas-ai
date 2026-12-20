"""Stream, filter and deduplicate licensed public conversation datasets into JSONL."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

DATASET_ID = "HuggingFaceH4/ultrachat_200k"

_REFUSAL_PATTERNS = (
    re.compile(r"\bi\s+(?:don't|do\s+not)\s+have\s+access\s+to\b", re.I),
    re.compile(r"\bas\s+an?\s+ai(?:\s+language\s+model)?\b", re.I),
    re.compile(r"\bi(?:'m|\s+am)\s+sorry,?\s+but\s+(?:as\s+an?\s+ai|i\s+(?:can't|cannot))\b", re.I),
    re.compile(r"\bi\s+(?:can't|cannot)\s+(?:browse|access)\s+the\s+internet\b", re.I),
    re.compile(
        r"\bi\s+do\s+not\s+have\s+personal\s+(?:feelings|opinions|beliefs|experiences)\b",
        re.I,
    ),
    re.compile(r"\bi(?:'m|\s+am)\s+just\s+an?\s+ai\b", re.I),
)


def is_refusal_or_boilerplate(text: str) -> bool:
    """Detect common synthetic-assistant refusal openers that degrade small models."""
    head = text.strip()[:260]
    if not head:
        return True
    return any(pattern.search(head) for pattern in _REFUSAL_PATTERNS)


def normalize_messages(
    raw_messages: Any,
    max_turns: int = 0,
) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list):
        return []
    normalized: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        if role in {"human", "prompter"}:
            role = "user"
        elif role in {"gpt", "bot"}:
            role = "assistant"
        content = str(item.get("content", "")).strip()
        if role in {"system", "user", "assistant"} and content:
            normalized.append({"role": role, "content": content})
    if max_turns > 0:
        normalized = normalized[:max_turns]
    return normalized


def _prompt_fingerprint(messages: list[dict[str, str]]) -> str:
    first_user = next(
        (m["content"] for m in messages if m["role"] == "user"),
        messages[0]["content"] if messages else "",
    )
    return re.sub(r"\s+", " ", first_user.casefold()).strip()[:200]


def curate_conversations(
    rows: Iterable[dict[str, Any]],
    *,
    limit: int = 0,
    filter_quality: bool = True,
    max_turns: int = 4,
    max_message_chars: int = 1600,
    min_assistant_chars: int = 10,
    deduplicate: bool = True,
) -> tuple[list[dict[str, list[dict[str, str]]]], dict[str, int]]:
    """Filter raw conversation rows for concise, coherent, non-refusal training."""
    kept: list[dict[str, list[dict[str, str]]]] = []
    seen_prompts: set[str] = set()
    stats = {
        "scanned": 0,
        "kept": 0,
        "dropped_invalid": 0,
        "dropped_refusal": 0,
        "dropped_length": 0,
        "dropped_duplicate": 0,
    }

    for row in rows:
        stats["scanned"] += 1
        messages = normalize_messages(
            row.get("messages"),
            max_turns=max_turns if filter_quality else 0,
        )
        roles = [m["role"] for m in messages]
        if len(messages) < 2 or "assistant" not in roles:
            stats["dropped_invalid"] += 1
            continue

        if filter_quality:
            assistant_messages = [m["content"] for m in messages if m["role"] == "assistant"]
            if any(is_refusal_or_boilerplate(text) for text in assistant_messages):
                stats["dropped_refusal"] += 1
                continue
            if any(len(text) < min_assistant_chars for text in assistant_messages):
                stats["dropped_length"] += 1
                continue
            if max_message_chars > 0 and any(
                len(m["content"]) > max_message_chars for m in messages
            ):
                stats["dropped_length"] += 1
                continue

        if deduplicate and filter_quality:
            fp = _prompt_fingerprint(messages)
            if fp in seen_prompts:
                stats["dropped_duplicate"] += 1
                continue
            seen_prompts.add(fp)

        kept.append({"messages": messages})
        stats["kept"] += 1
        if limit > 0 and len(kept) >= limit:
            break

    return kept, stats


def prepare(
    output: str,
    limit: int,
    dataset_id: str = DATASET_ID,
    *,
    split: str = "train_sft",
    filter_quality: bool = True,
    max_turns: int = 4,
    max_message_chars: int = 1600,
    input_jsonl: str | None = None,
) -> int:
    if input_jsonl:
        source_path = Path(input_jsonl)
        if not source_path.is_file():
            raise FileNotFoundError(f"Input JSONL not found: {source_path}")

        def row_iter() -> Iterable[dict[str, Any]]:
            with source_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    payload = json.loads(line)
                    if isinstance(payload, dict):
                        yield payload

        rows_source: Iterable[dict[str, Any]] = row_iter()
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError('Install the data extra with: pip install -e ".[data]"') from exc
        rows_source = load_dataset(dataset_id, split=split, streaming=True)

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    curated, stats = curate_conversations(
        rows_source,
        limit=limit,
        filter_quality=filter_quality,
        max_turns=max_turns,
        max_message_chars=max_message_chars,
    )
    if not curated:
        destination.unlink(missing_ok=True)
        raise RuntimeError("The selected dataset yielded no usable conversations.")

    with destination.open("w", encoding="utf-8") as handle:
        for item in curated:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"Wrote {stats['kept']:,} conversations to {destination} "
        f"(scanned {stats['scanned']:,}; dropped refusal={stats['dropped_refusal']:,}, "
        f"length={stats['dropped_length']:,}, duplicate={stats['dropped_duplicate']:,}, "
        f"invalid={stats['dropped_invalid']:,})."
    )
    return stats["kept"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare conversation data for Atlas.")
    parser.add_argument("--output", default="data/ultrachat.jsonl")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--split", default="train_sft")
    parser.add_argument(
        "--input",
        dest="input_jsonl",
        default=None,
        help="filter an existing local JSONL file instead of streaming from Hugging Face",
    )
    parser.add_argument(
        "--filter-quality",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="drop boilerplate refusals, duplicates and overly long messages",
    )
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-message-chars", type=int, default=1600)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    prepare(
        args.output,
        args.limit,
        args.dataset,
        split=args.split,
        filter_quality=args.filter_quality,
        max_turns=args.max_turns,
        max_message_chars=args.max_message_chars,
        input_jsonl=args.input_jsonl,
    )


if __name__ == "__main__":
    main()
