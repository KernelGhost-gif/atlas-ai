"""Stream, filter, balance and mix public conversation datasets into JSONL."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

DATASET_ID = "HuggingFaceH4/ultrachat_200k"

_REFUSAL_PATTERNS = (
    re.compile(r"\bi\s+(?:don't|do\s+not)\s+have\s+(?:access|information|personal|data)\b", re.I),
    re.compile(r"\bi\s+(?:don't|do\s+not)\s+have\b", re.I),
    re.compile(r"\bas\s+an?\s+ai(?:\s+language\s+model)?\b", re.I),
    re.compile(r"\bas\s+a\s+language\s+model\b", re.I),
    re.compile(r"\bi(?:'m|\s+am)\s+sorry,?\s+but\s+(?:as\s+an?\s+ai|i\s+(?:can't|cannot))\b", re.I),
    re.compile(r"\bi(?:'m|\s+am)\s+sorry,?\s+i\s+(?:can't|cannot|don't|do\s+not)\b", re.I),
    re.compile(r"\bi\s+(?:can't|cannot)\s+(?:browse|access|provide|help\s+with)\b", re.I),
    re.compile(r"\bi(?:'m|\s+am)\s+unable\s+to\b", re.I),
    re.compile(r"\bi(?:'m|\s+am)\s+just\s+an?\s+ai\b", re.I),
    re.compile(r"\bthere\s+is\s+(?:not\s+enough|no)\s+information\b", re.I),
    re.compile(r"\bunfortunately,?\s+i\s+(?:can't|cannot|don't|do\s+not)\b", re.I),
)

_RECIPE_PROMPT = re.compile(
    r"\b(recipe|cook|cooking|bake|baking|ingredient|dish|meal|soup|sauce|cake|salad|dinner|lunch|breakfast)\b",
    re.I,
)
_RECIPE_ANSWER = re.compile(
    r"(?:\bingredients\s*(?::|\n|1[.)]|\d+\s)|\btablespoons?\b|\bteaspoons?\b|"
    r"\bpreheat\s+the\s+oven\b|\bcup\s+of\s+water\b|\bcups?,?\s+chopped\b)",
    re.I,
)
_DISAMBIGUATION_MARKERS = (
    "may refer to:",
    "can refer to:",
    "is a list of",
    "this disambiguation page",
)
_POEM_PROMPT = re.compile(r"\b(poem|poetry|haiku|sonnet|rhyme|verse|song|lyrics)\b", re.I)


def is_refusal_or_boilerplate(text: str) -> bool:
    """Detect synthetic-assistant refusal openers that degrade small models."""
    head = text.strip()[:260]
    if not head:
        return True
    return any(pattern.search(head) for pattern in _REFUSAL_PATTERNS)


def is_unsolicited_recipe(user_text: str, assistant_text: str) -> bool:
    """Drop recipe/ingredient dumps unless the prompt actually asked for food."""
    if _RECIPE_PROMPT.search(user_text):
        return False
    return bool(_RECIPE_ANSWER.search(assistant_text))


def is_unsolicited_poem(user_text: str, assistant_text: str) -> bool:
    """Detect short verse/stanza answers when the prompt did not ask for poetry."""
    if _POEM_PROMPT.search(user_text):
        return False
    lines = [line.strip() for line in assistant_text.splitlines() if line.strip()]
    if len(lines) < 4:
        return False
    short_lines = sum(1 for line in lines if 8 <= len(line) <= 60)
    bullet_lines = sum(1 for line in lines if re.match(r"^([-*•]|\d+[.)])\s+", line))
    if bullet_lines >= len(lines) // 2:
        return False
    return short_lines / len(lines) >= 0.8 and ":" not in lines[0]


def assistant_opener_key(text: str, words: int = 2) -> str:
    """Normalized leading N-word signature used to cap repetitive templates."""
    tokens = re.findall(r"[a-z0-9']+", text.casefold())
    if not tokens:
        return ""
    return " ".join(tokens[:words])


def row_to_messages(row: dict[str, Any], max_turns: int = 0) -> list[dict[str, str]]:
    """Convert UltraChat, Dolly or Alpaca dataset rows into normalized messages."""
    raw_messages = row.get("messages")
    if isinstance(raw_messages, list):
        return normalize_messages(raw_messages, max_turns=max_turns)

    instruction = row.get("instruction")
    if isinstance(instruction, str) and instruction.strip():
        context = row.get("context", row.get("input", ""))
        response = row.get("response", row.get("output", ""))
        if isinstance(response, str) and response.strip():
            user_content = instruction.strip()
            if isinstance(context, str) and context.strip():
                user_content = f"{user_content}\n\n{context.strip()}"
            return [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": response.strip()},
            ]
    return []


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
    max_message_chars: int = 1800,
    min_assistant_chars: int = 12,
    deduplicate: bool = True,
    max_opener_fraction: float = 0.03,
    max_poem_fraction: float = 0.04,
) -> tuple[list[dict[str, list[dict[str, str]]]], dict[str, Any]]:
    """Filter raw rows for concise, coherent, diverse, non-template training data."""
    kept: list[dict[str, list[dict[str, str]]]] = []
    seen_prompts: set[str] = set()
    opener_counts: Counter[str] = Counter()
    poem_count = 0
    opener_cap = (
        max(1, int(limit * max_opener_fraction))
        if (filter_quality and limit > 0 and max_opener_fraction > 0)
        else 0
    )
    poem_cap = (
        max(1, int(limit * max_poem_fraction))
        if (filter_quality and limit > 0 and max_poem_fraction > 0)
        else 0
    )
    stats: dict[str, Any] = {
        "scanned": 0,
        "kept": 0,
        "dropped_invalid": 0,
        "dropped_refusal": 0,
        "dropped_recipe": 0,
        "dropped_poem_cap": 0,
        "dropped_opener_cap": 0,
        "dropped_length": 0,
        "dropped_duplicate": 0,
    }

    for row in rows:
        stats["scanned"] += 1
        messages = row_to_messages(row, max_turns=max_turns if filter_quality else 0)
        roles = [m["role"] for m in messages]
        if len(messages) < 2 or "assistant" not in roles:
            stats["dropped_invalid"] += 1
            continue

        first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
        assistant_messages = [m["content"] for m in messages if m["role"] == "assistant"]
        first_assistant = assistant_messages[0]

        if filter_quality:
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
            if any(is_unsolicited_recipe(first_user, text) for text in assistant_messages):
                stats["dropped_recipe"] += 1
                continue
            if is_unsolicited_poem(first_user, first_assistant):
                if poem_cap and poem_count >= poem_cap:
                    stats["dropped_poem_cap"] += 1
                    continue
                poem_count += 1

        if deduplicate and filter_quality:
            fp = _prompt_fingerprint(messages)
            if fp in seen_prompts:
                stats["dropped_duplicate"] += 1
                continue
            seen_prompts.add(fp)

        opener = assistant_opener_key(first_assistant)
        if filter_quality and opener:
            dynamic_cap = (
                opener_cap
                if opener_cap
                else (
                    max(5, int((len(kept) + 1) * max_opener_fraction))
                    if max_opener_fraction > 0 and len(kept) >= 200
                    else 0
                )
            )
            if dynamic_cap and opener_counts[opener] >= dynamic_cap:
                stats["dropped_opener_cap"] += 1
                continue
            opener_counts[opener] += 1

        kept.append({"messages": messages})
        stats["kept"] += 1
        if limit > 0 and len(kept) >= limit:
            break

    stats["top_openers"] = opener_counts.most_common(5)
    return kept, stats


def pretrain_row_to_text(row: dict[str, Any], max_chars: int = 1800) -> str:
    """Convert Wikipedia or TinyStories rows into clean plain-English documents."""
    raw_text = row.get("text")
    if not isinstance(raw_text, str):
        return ""
    text = raw_text.strip()
    if len(text) < 160:
        return ""
    lowered_head = text[:260].casefold()
    if any(marker in lowered_head for marker in _DISAMBIGUATION_MARKERS):
        return ""

    # Trim at paragraph or sentence boundary so pretraining docs stay self-contained.
    if max_chars > 0 and len(text) > max_chars:
        cut = text[:max_chars]
        para_break = cut.rfind("\n\n")
        if para_break >= max_chars // 2:
            cut = cut[:para_break]
        else:
            sent_break = max(cut.rfind(". "), cut.rfind(".\n"))
            if sent_break >= max_chars // 2:
                cut = cut[: sent_break + 1]
        text = cut.strip()

    # Drop boilerplate reference sections sometimes left at the end of Wikipedia leads.
    text = re.split(
        r"\n+(?:References|See also|External links|Further reading)\s*\n",
        text,
        maxsplit=1,
    )[0].strip()
    if len(text) < 120:
        return ""

    title = row.get("title")
    if isinstance(title, str) and title.strip():
        clean_title = title.strip()
        if "(disambiguation)" in clean_title.casefold():
            return ""
        return f"{clean_title}\n{text}"
    return text


def curate_pretrain_docs(
    rows: Iterable[dict[str, Any]],
    *,
    limit: int = 0,
    max_chars: int = 1800,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    kept: list[dict[str, str]] = []
    seen: set[str] = set()
    stats = {"scanned": 0, "kept": 0, "dropped": 0, "dropped_duplicate": 0}
    for row in rows:
        stats["scanned"] += 1
        text = pretrain_row_to_text(row, max_chars=max_chars)
        if not text:
            stats["dropped"] += 1
            continue
        fp = re.sub(r"\s+", " ", text[:160].casefold()).strip()
        if fp in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(fp)
        kept.append({"text": text})
        stats["kept"] += 1
        if limit > 0 and len(kept) >= limit:
            break
    return kept, stats


def _parse_dataset_spec(spec: str, default_limit: int) -> tuple[str, str | None, int]:
    """Parse ``dataset_id``, ``dataset_id:count``, or ``dataset_id:config:count``."""
    parts = [part.strip() for part in spec.split(":")]
    if len(parts) == 3:
        try:
            count = int(parts[2])
            if count >= 0:
                return parts[0], parts[1] or None, count
        except ValueError:
            pass
    if len(parts) == 2:
        try:
            count = int(parts[1])
            if count >= 0:
                return parts[0], None, count
        except ValueError:
            return parts[0], parts[1] or None, default_limit
    return spec.strip(), None, default_limit


def _stream_hf_dataset(
    dataset_id: str,
    split: str,
    config: str | None = None,
) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    # UltraChat uses ``train_sft``; Wikipedia/TinyStories/Dolly/Alpaca use ``train``.
    candidate_splits = [split]
    for fallback in ("train_sft", "train"):
        if fallback not in candidate_splits:
            candidate_splits.append(fallback)
    last_error: Exception | None = None
    for candidate in candidate_splits:
        try:
            if config:
                return load_dataset(dataset_id, config, split=candidate, streaming=True)
            return load_dataset(dataset_id, split=candidate, streaming=True)
        except ValueError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def prepare(
    output: str,
    limit: int,
    dataset_id: str = DATASET_ID,
    *,
    mode: str = "sft",
    datasets: Sequence[str] | None = None,
    split: str = "train_sft",
    filter_quality: bool = True,
    max_turns: int = 4,
    max_message_chars: int = 1800,
    max_opener_fraction: float = 0.03,
    max_poem_fraction: float = 0.04,
    seed: int = 1337,
    input_jsonl: str | None = None,
) -> int:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined: list[dict[str, Any]] = []

    if mode == "pretrain":
        try:
            import datasets as _datasets  # noqa: F401
        except ImportError as exc:
            raise RuntimeError('Install the data extra with: pip install -e ".[data]"') from exc

        specs = list(datasets) if datasets else [dataset_id]
        for raw_spec in specs:
            ds_name, ds_config, ds_limit = _parse_dataset_spec(raw_spec, limit)
            rows_source = _stream_hf_dataset(ds_name, "train", config=ds_config)
            curated_docs, pre_stats = curate_pretrain_docs(
                rows_source,
                limit=ds_limit,
                max_chars=max_message_chars,
            )
            combined.extend(curated_docs)
            label = f"{ds_name}:{ds_config}" if ds_config else ds_name
            print(
                f"[pretrain {label}] kept={pre_stats['kept']:,} scanned={pre_stats['scanned']:,} "
                f"dropped={pre_stats['dropped']:,} dup={pre_stats['dropped_duplicate']:,}"
            )

        if not combined:
            destination.unlink(missing_ok=True)
            raise RuntimeError("The selected pretraining dataset(s) yielded no documents.")

        random.Random(seed).shuffle(combined)
        with destination.open("w", encoding="utf-8") as handle:
            for item in combined:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote {len(combined):,} shuffled pretraining documents to {destination}.")
        return len(combined)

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

        curated, stats = curate_conversations(
            row_iter(),
            limit=limit,
            filter_quality=filter_quality,
            max_turns=max_turns,
            max_message_chars=max_message_chars,
            max_opener_fraction=max_opener_fraction,
            max_poem_fraction=max_poem_fraction,
        )
        combined.extend(curated)
        print(
            f"[{source_path.name}] kept={stats['kept']:,} scanned={stats['scanned']:,} "
            f"dropped(refusal={stats['dropped_refusal']:,}, recipe={stats['dropped_recipe']:,}, "
            f"poem={stats['dropped_poem_cap']:,}, opener={stats['dropped_opener_cap']:,}, "
            f"length={stats['dropped_length']:,}, dup={stats['dropped_duplicate']:,}) "
            f"top_openers={stats['top_openers']}"
        )
    else:
        try:
            import datasets as _datasets  # noqa: F401
        except ImportError as exc:
            raise RuntimeError('Install the data extra with: pip install -e ".[data]"') from exc

        specs = list(datasets) if datasets else [dataset_id]
        for raw_spec in specs:
            ds_name, ds_config, ds_limit = _parse_dataset_spec(raw_spec, limit)
            rows_source = _stream_hf_dataset(ds_name, split, config=ds_config)
            curated, stats = curate_conversations(
                rows_source,
                limit=ds_limit,
                filter_quality=filter_quality,
                max_turns=max_turns,
                max_message_chars=max_message_chars,
                max_opener_fraction=max_opener_fraction,
                max_poem_fraction=max_poem_fraction,
            )
            combined.extend(curated)
            print(
                f"[{ds_name}] kept={stats['kept']:,} scanned={stats['scanned']:,} "
                f"dropped(refusal={stats['dropped_refusal']:,}, "
                f"recipe={stats['dropped_recipe']:,}, "
                f"poem={stats['dropped_poem_cap']:,}, opener={stats['dropped_opener_cap']:,}, "
                f"length={stats['dropped_length']:,}, dup={stats['dropped_duplicate']:,}) "
                f"top_openers={stats['top_openers']}"
            )

    if not combined:
        destination.unlink(missing_ok=True)
        raise RuntimeError("The selected dataset(s) yielded no usable conversations.")

    random.Random(seed).shuffle(combined)
    with destination.open("w", encoding="utf-8") as handle:
        for item in combined:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(combined):,} shuffled conversations to {destination}.")
    return len(combined)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare conversation data for Atlas.")
    parser.add_argument(
        "--mode",
        choices=["sft", "pretrain"],
        default="sft",
        help="sft writes conversation messages; pretrain writes plain-English text docs",
    )
    parser.add_argument("--output", default="data/ultrachat.jsonl")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=(
            "mix multiple datasets, e.g. "
            "databricks/databricks-dolly-15k:6000 yahma/alpaca-cleaned:6000"
        ),
    )
    parser.add_argument("--split", default="train_sft")
    parser.add_argument("--seed", type=int, default=1337)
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
        help="drop refusals, unsolicited recipes, duplicates and repetitive openers",
    )
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-message-chars", type=int, default=1800)
    parser.add_argument("--max-opener-fraction", type=float, default=0.03)
    parser.add_argument("--max-poem-fraction", type=float, default=0.04)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    prepare(
        args.output,
        args.limit,
        args.dataset,
        mode=args.mode,
        datasets=args.datasets,
        split=args.split,
        filter_quality=args.filter_quality,
        max_turns=args.max_turns,
        max_message_chars=args.max_message_chars,
        max_opener_fraction=args.max_opener_fraction,
        max_poem_fraction=args.max_poem_fraction,
        seed=args.seed,
        input_jsonl=args.input_jsonl,
    )


if __name__ == "__main__":
    main()
