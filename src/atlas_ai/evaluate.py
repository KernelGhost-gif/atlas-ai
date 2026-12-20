"""Deterministic, small-scope capability checks for Atlas checkpoints."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from atlas_ai.chat import load_checkpoint, reply

BENCHMARK_VERSION = 1
DEFAULT_MINIMUM_PASSES = 3
BENCHMARK: tuple[dict[str, str], ...] = (
    {
        "name": "exact_instruction_copy",
        "prompt": "Reply with exactly this identifier and nothing else: ORCHID-731.",
        "expected": "ORCHID-731",
        "pattern": r"^\s*ORCHID-731[.!]?\s*$",
    },
    {
        "name": "basic_arithmetic",
        "prompt": "What is 2 + 2? Answer with the number only.",
        "expected": "4 as a standalone number",
        "pattern": r"^\s*4[.!]?\s*$",
    },
    {
        "name": "basic_geography",
        "prompt": "What is the capital city of France? Answer only with the city name.",
        "expected": "Paris",
        "pattern": r"^\s*paris[.!]?\s*$",
    },
    {
        "name": "basic_science",
        "prompt": (
            "What process do green plants use to convert light energy into "
            "chemical energy? Answer only with the process name."
        ),
        "expected": "photosynthesis",
        "pattern": r"^\s*photosynthesis[.!]?\s*$",
    },
    {
        "name": "numeric_comparison",
        "prompt": "Which number is greater, 8 or 5? Answer only with the greater digit.",
        "expected": "8 as a standalone number",
        "pattern": r"^\s*8[.!]?\s*$",
    },
)


def score_answers(
    answers: dict[str, str],
    minimum_passes: int = DEFAULT_MINIMUM_PASSES,
) -> dict[str, Any]:
    """Score generated answers against the versioned deterministic benchmark."""
    if not 0 <= minimum_passes <= len(BENCHMARK):
        raise ValueError(
            f"minimum_passes must be between 0 and {len(BENCHMARK)}."
        )

    results: list[dict[str, Any]] = []
    for case in BENCHMARK:
        answer = answers.get(case["name"], "")
        passed = bool(
            answer.strip()
            and re.search(case["pattern"], answer, flags=re.IGNORECASE)
        )
        results.append(
            {
                "name": case["name"],
                "prompt": case["prompt"],
                "expected": case["expected"],
                "answer": answer,
                "passed": passed,
            }
        )

    passed_count = sum(bool(item["passed"]) for item in results)
    total = len(results)
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "passed": passed_count,
        "total": total,
        "score": passed_count / total if total else 0.0,
        "minimum_passes": minimum_passes,
        "promotion_eligible": passed_count >= minimum_passes,
        "cases": results,
    }


def repetition_metrics(answers: list[str]) -> dict[str, float | str]:
    """Compute lightweight fluency, loop and cross-prompt opener diagnostics."""
    if not answers:
        return {
            "avg_words": 0.0,
            "distinct_2": 0.0,
            "repeat_3gram_rate": 0.0,
            "opener_diversity": 0.0,
            "top_repeated_opener": "",
        }

    total_words = 0
    total_bigrams = 0
    unique_bigrams: set[tuple[str, str]] = set()
    total_trigrams = 0
    repeated_trigrams = 0
    opener_counts: dict[str, int] = {}

    for answer in answers:
        words = re.findall(r"[a-z0-9']+", answer.casefold())
        total_words += len(words)
        if words:
            opener = " ".join(words[:3])
            opener_counts[opener] = opener_counts.get(opener, 0) + 1
        if len(words) >= 2:
            bigrams = list(zip(words, words[1:], strict=False))
            total_bigrams += len(bigrams)
            unique_bigrams.update(bigrams)
        if len(words) >= 3:
            trigrams = list(zip(words, words[1:], words[2:], strict=False))
            total_trigrams += len(trigrams)
            repeated_trigrams += len(trigrams) - len(set(trigrams))

    top_opener = ""
    if opener_counts:
        best_opener, best_count = max(
            opener_counts.items(),
            key=lambda item: (item[1], item[0]),
        )
        if best_count > 1:
            top_opener = f"{best_opener!r} ({best_count}/{len(answers)})"

    return {
        "avg_words": round(total_words / len(answers), 2),
        "distinct_2": round(len(unique_bigrams) / total_bigrams, 4) if total_bigrams else 0.0,
        "repeat_3gram_rate": (
            round(repeated_trigrams / total_trigrams, 4) if total_trigrams else 0.0
        ),
        "opener_diversity": round(len(opener_counts) / len(answers), 4),
        "top_repeated_opener": top_opener,
    }


def evaluate_checkpoint(
    checkpoint: str | Path,
    max_new_tokens: int = 48,
    minimum_passes: int = DEFAULT_MINIMUM_PASSES,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> dict[str, Any]:
    """Run the benchmark with greedy decoding so repeated runs are comparable."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")

    model, tokenizer, device, step = load_checkpoint(checkpoint, "cpu")
    answers: dict[str, str] = {}
    for case in BENCHMARK:
        answers[case["name"]] = reply(
            model,
            tokenizer,
            device,
            [{"role": "user", "content": case["prompt"]}],
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=repetition_penalty,
            frequency_penalty=0.0,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

    report = score_answers(answers, minimum_passes=minimum_passes)
    report["checkpoint_step"] = step
    report["architecture"] = model.config.architecture
    report["decoding"] = "greedy"
    report["max_new_tokens"] = max_new_tokens
    report["repetition_penalty"] = repetition_penalty
    report["no_repeat_ngram_size"] = no_repeat_ngram_size
    report["fluency"] = repetition_metrics(list(answers.values()))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Atlas's deterministic capability benchmark."
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory.")
    parser.add_argument(
        "--output",
        default="evaluation.json",
        help="Path for the machine-readable evaluation report.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--minimum-passes",
        type=int,
        default=DEFAULT_MINIMUM_PASSES,
        help="Minimum passed tasks required before a candidate can be promoted.",
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = evaluate_checkpoint(
        args.checkpoint,
        max_new_tokens=args.max_new_tokens,
        minimum_passes=args.minimum_passes,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    status = (
        "eligible for promotion"
        if report["promotion_eligible"]
        else "not eligible for promotion"
    )
    print(
        f"Atlas benchmark: {report['passed']}/{report['total']} passed; "
        f"candidate is {status}."
    )


if __name__ == "__main__":
    main()
