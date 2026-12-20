"""Run a fixed prompt suite against a real Atlas checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from atlas_ai.agent import AtlasAgent
from atlas_ai.chat import load_checkpoint, reply
from atlas_ai.evaluate import repetition_metrics

PROMPTS: tuple[str, ...] = (
    "Hello. Introduce yourself in one sentence.",
    "Explain photosynthesis to a Grade 6 student.",
    "Why are neutrons needed in an atom?",
    "What is the difference between conduction and radiation?",
    "What is the capital of Japan?",
    "What is 27 * 14? Give the result.",
    "Give three simple ways to save water.",
    "Write a short two-line poem about rain.",
    "Write a Python function that reverses a string.",
)


def run_samples(
    checkpoint: str,
    label: str,
    max_new_tokens: int = 72,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    no_repeat_ngram_size: int = 0,
) -> str:
    model, tokenizer, device, step = load_checkpoint(checkpoint, "cpu")

    def generate(history: list[dict[str, str]]) -> str:
        return reply(
            model,
            tokenizer,
            device,
            history,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

    agent = AtlasAgent(generate)
    neural_answers: list[str] = []
    entries: list[str] = []

    for index, prompt in enumerate(PROMPTS, start=1):
        history = [{"role": "user", "content": prompt}]
        result = agent.respond(prompt, history)
        answer = result.answer.strip()
        if not answer:
            raise RuntimeError(f"Atlas returned an empty answer for prompt {index}.")
        if result.tool_name is None or result.tool_name == "coding.generate":
            neural_answers.append(answer)
        entries.extend(
            [
                f"## {index}. {prompt}",
                "",
                f"**Execution path:** {result.tool_name or 'neural model'}",
                "",
                answer,
                "",
            ]
        )

    fluency = repetition_metrics(neural_answers)
    decode_desc = (
        f"greedy (temperature 0, rep={repetition_penalty:g}, "
        f"freq={frequency_penalty:g}, no_repeat_ngram={no_repeat_ngram_size})"
        if temperature <= 0
        else (
            f"sampled (temperature {temperature:g}, top_k={top_k}, top_p={top_p:g}, "
            f"rep={repetition_penalty:g}, freq={frequency_penalty:g}, "
            f"no_repeat_ngram={no_repeat_ngram_size})"
        )
    )
    header = [
        f"# Atlas generated replies — {label}",
        "",
        f"- Checkpoint: {checkpoint}",
        f"- Architecture: {model.config.architecture} ({model.count_parameters():,} params)",
        f"- Training step recorded in checkpoint: {step}",
        f"- Decode mode: {decode_desc}",
        f"- Distinct-2: {fluency['distinct_2']:.4f} | "
        f"3-gram repeat rate: {fluency['repeat_3gram_rate']:.4f} | "
        f"Avg words: {fluency['avg_words']:.1f}",
        "",
    ]
    return "\n".join(header + entries)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate reproducible sample replies from an Atlas checkpoint."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", default="checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=72)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive.")
    report = run_samples(
        args.checkpoint,
        args.label,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        frequency_penalty=args.frequency_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
