"""Conversation serialization and local training-data loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas_ai.tokenizer import SPECIAL_TOKENS

DEFAULT_SYSTEM_PROMPT = (
    "You are Atlas, a helpful conversational AI. Answer clearly and concisely."
)


def serialize_conversation(
    messages: list[dict[str, Any]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    parts = [SPECIAL_TOKENS[1], system_prompt, "\n"]
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        if role in {"human", "prompter"}:
            role = "user"
        elif role in {"gpt", "bot"}:
            role = "assistant"
        if role not in {"system", "user", "assistant"}:
            continue
        content = message.get("content", message.get("text", message.get("value", "")))
        if not isinstance(content, str) or not content.strip():
            continue
        marker = {
            "system": SPECIAL_TOKENS[1],
            "user": SPECIAL_TOKENS[2],
            "assistant": SPECIAL_TOKENS[3],
        }[role]
        parts.extend((marker, content.strip(), "\n"))
    parts.append(SPECIAL_TOKENS[4])
    return "".join(parts)


def _assistant_example(text: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Represent unlabelled corpus text as an assistant training target."""
    content = text.strip()
    if not content:
        return ""
    return serialize_conversation(
        [{"role": "assistant", "content": content}],
        system_prompt=system_prompt,
    )


def _row_to_text(row: Any, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    if isinstance(row, str):
        return _assistant_example(row, system_prompt=system_prompt)
    if not isinstance(row, dict):
        return ""
    messages = row.get("messages")
    if isinstance(messages, list):
        return serialize_conversation(messages, system_prompt=system_prompt)
    conversations = row.get("conversations")
    if isinstance(conversations, list):
        normalized = []
        for message in conversations:
            if not isinstance(message, dict):
                continue
            role = message.get("role", message.get("from", ""))
            content = message.get("content", message.get("value", ""))
            normalized.append({"role": role, "content": content})
        return serialize_conversation(normalized, system_prompt=system_prompt)
    if isinstance(row.get("text"), str):
        return _assistant_example(row["text"], system_prompt=system_prompt)
    prompt = row.get("prompt")
    answer = row.get("completion", row.get("response"))
    if isinstance(prompt, str) and isinstance(answer, str):
        return serialize_conversation(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
            system_prompt=system_prompt,
        )
    return ""


def load_training_texts(
    path: str | Path,
    limit: int | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[str]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Training data not found: {source}")

    if source.suffix.lower() == ".txt":
        texts = [
            example
            for line in source.read_text(encoding="utf-8").splitlines()
            if (example := _assistant_example(line, system_prompt=system_prompt))
        ]
    elif source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else [payload]
        texts = [
            text
            for text in (_row_to_text(row, system_prompt=system_prompt) for row in rows)
            if text
        ]
    else:
        texts = []
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL row in {source}: {exc}") from exc
                text = _row_to_text(row, system_prompt=system_prompt)
                if text:
                    texts.append(text)
                    if limit and len(texts) >= limit:
                        break

    if limit:
        texts = texts[:limit]
    if not texts:
        raise ValueError(f"No usable training examples were found in {source}")
    return texts


def load_pretrain_texts(path: str | Path, limit: int | None = None) -> list[str]:
    """Load plain-English pretraining documents terminated by ``<|eot|>``."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Pretraining data not found: {source}")

    eot = SPECIAL_TOKENS[4]
    texts: list[str] = []
    if source.suffix.lower() == ".txt":
        for line in source.read_text(encoding="utf-8").splitlines():
            content = line.strip()
            if content:
                texts.append(content + eot)
                if limit and len(texts) >= limit:
                    break
    else:
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, str):
                    content = row.strip()
                elif isinstance(row, dict) and isinstance(row.get("text"), str):
                    content = row["text"].strip()
                else:
                    content = ""
                if content:
                    texts.append(content + eot)
                    if limit and len(texts) >= limit:
                        break

    if not texts:
        raise ValueError(f"No usable pretraining documents were found in {source}")
    return texts

