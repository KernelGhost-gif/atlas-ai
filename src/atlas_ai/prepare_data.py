"""Stream a licensed public conversation dataset into local JSONL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

DATASET_ID = "HuggingFaceH4/ultrachat_200k"


def prepare(output: str, limit: int, dataset_id: str = DATASET_ID) -> int:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError('Install the data extra with: pip install -e ".[data]"') from exc

    stream = load_dataset(dataset_id, split="train_sft", streaming=True)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for row in stream:
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                continue
            normalized = []
            for item in messages:
                if isinstance(item, dict):
                    normalized.append(
                        {
                            "role": item.get("role", ""),
                            "content": item.get("content", ""),
                        }
                    )
            if len(normalized) < 2:
                continue
            handle.write(json.dumps({"messages": normalized}, ensure_ascii=False) + "\n")
            count += 1
            if limit > 0 and count >= limit:
                break

    if count == 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError("The selected dataset yielded no usable conversations.")
    print(f"Wrote {count:,} conversations to {destination}")
    return count


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare conversation data for Atlas.")
    parser.add_argument("--output", default="data/ultrachat.jsonl")
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--dataset", default=DATASET_ID)
    args = parser.parse_args(argv)
    prepare(args.output, args.limit, args.dataset)


if __name__ == "__main__":
    main()
