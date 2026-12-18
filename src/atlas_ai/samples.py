"""Run a fixed prompt suite against a real Atlas checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from atlas_ai.agent import AtlasAgent
from atlas_ai.chat import load_checkpoint, reply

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


def run_samples(checkpoint: str, label: str, max_new_tokens: int = 72) -> str:
    model, tokenizer, device, step = load_checkpoint(checkpoint, "cpu")

    def generate(history: list[dict[str, str]]) -> str:
        return reply(
            model,
            tokenizer,
            device,
            history,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
        )

    agent = AtlasAgent(generate)
    sections = [
        f"# Atlas generated replies — {label}",
        "",
        f"- Checkpoint: {checkpoint}",
        f"- Training step recorded in checkpoint: {step}",
        "- Decode mode: greedy (temperature 0)",
        "- These are raw application replies; no editing or cleanup is applied.",
        "",
    ]

    for index, prompt in enumerate(PROMPTS, start=1):
        history = [{"role": "user", "content": prompt}]
        result = agent.respond(prompt, history)
        answer = result.answer.strip()
        if not answer:
            raise RuntimeError(f"Atlas returned an empty answer for prompt {index}.")
        sections.extend(
            [
                f"## {index}. {prompt}",
                "",
                f"**Execution path:** {result.tool_name or 'neural model'}",
                "",
                answer,
                "",
            ]
        )

    return "\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate reproducible sample replies from an Atlas checkpoint."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", default="checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=72)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive.")
    report = run_samples(args.checkpoint, args.label, args.max_new_tokens)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
