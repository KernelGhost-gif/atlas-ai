from pathlib import Path

import pytest

from atlas_ai.agent import AtlasAgent
from atlas_ai.knowledge import KnowledgeBase
from atlas_ai.tools import ArithmeticError, calculate_expression, calculate_question


def test_calculator_handles_operator_precedence_and_parentheses() -> None:
    assert calculate_expression("(12 + 3) * 4") == 60
    assert calculate_expression("2 + 3 * 4") == 14
    assert calculate_expression("2 ** 5") == 32


def test_calculator_extracts_expressions_from_natural_language() -> None:
    answer = calculate_question("What is 2 + 2? Explain briefly.")
    assert answer == "Calculated with Atlas's calculator:\n2 + 2 = 4"


def test_calculator_does_not_treat_dates_as_subtraction() -> None:
    assert calculate_question("What happened on 2026-12-06?") is None


def test_calculator_can_solve_multiple_expressions() -> None:
    answer = calculate_question("Calculate 2 + 2 and 3 * 4.")
    assert answer is not None
    assert "2 + 2 = 4" in answer
    assert "3 * 4 = 12" in answer


def test_calculator_rejects_code_execution() -> None:
    with pytest.raises(ArithmeticError):
        calculate_expression("__import__('os').system('echo unsafe')")


def test_calculator_rejects_division_by_zero_and_large_powers() -> None:
    with pytest.raises(ArithmeticError):
        calculate_expression("10 / 0")
    with pytest.raises(ArithmeticError):
        calculate_expression("2 ** 100")


def test_knowledge_index_retrieves_relevant_passage_with_citation(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "photosynthesis.md").write_text(
        "# Photosynthesis\n"
        "Plants use sunlight, water and carbon dioxide to make glucose.\n"
        "Chlorophyll in leaves captures light energy for this process.\n",
        encoding="utf-8",
    )
    (docs / "weather.txt").write_text(
        "Weather describes short-term atmospheric conditions.\n"
        "Climate describes long-term patterns in a region.\n",
        encoding="utf-8",
    )

    knowledge = KnowledgeBase.from_directory(docs)
    hits = knowledge.search("How do plants use sunlight for photosynthesis?")
    assert hits
    assert hits[0].source == "photosynthesis.md"
    assert "glucose" in hits[0].text
    assert hits[0].start_line == 1

    index_path = knowledge.save(tmp_path / "index.json")
    loaded = KnowledgeBase.load(index_path)
    assert loaded.search("chlorophyll captures light")[0].source == "photosynthesis.md"


def test_agent_executes_tools_before_neural_generation(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "science.md").write_text(
        "Plants use sunlight to make glucose through photosynthesis.",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)
    generator_calls: list[list[dict[str, str]]] = []

    def generator(history: list[dict[str, str]]) -> str:
        generator_calls.append(history)
        return "neural fallback"

    agent = AtlasAgent(generator, knowledge)
    math_result = agent.respond(
        "What is 25 * 4?",
        [{"role": "user", "content": "What is 25 * 4?"}],
    )
    assert math_result.tool_name == "calculator"
    assert "25 * 4 = 100" in math_result.answer

    retrieval_result = agent.respond(
        "How do plants use sunlight?",
        [{"role": "user", "content": "How do plants use sunlight?"}],
    )
    assert retrieval_result.tool_name == "knowledge.search"
    assert retrieval_result.sources == ("science.md:1-1",)
    assert "photosynthesis" in retrieval_result.answer
    assert not generator_calls

    fallback = agent.respond(
        "Tell me a joke.",
        [{"role": "user", "content": "Tell me a joke."}],
    )
    assert fallback.tool_name is None
    assert fallback.answer == "neural fallback"
    assert len(generator_calls) == 1
