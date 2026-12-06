"""Small, inspectable planner for supported Atlas tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from atlas_ai.tools import calculate_question


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    tool: str
    query: str
    objective: str


@dataclass(frozen=True)
class TaskPlan:
    strategy: str
    goal: str
    steps: tuple[PlanStep, ...]


def _clean_topic(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip(" \t\r\n.,;:!?")).strip()


def _comparison_topics(query: str) -> tuple[str, str] | None:
    text = query.strip()
    patterns = (
        r"\bcompare\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+?)"
        r"(?=\s+(?:based on|according to|using|from|in my|in the)\b|[?.!;]|$)",
        r"\bdifference between\s+(.+?)\s+and\s+(.+?)"
        r"(?=\s+(?:based on|according to|using|from|in my|in the)\b|[?.!;]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        left = _clean_topic(match.group(1))
        right = _clean_topic(match.group(2))
        if left and right and left.casefold() != right.casefold():
            return left, right
    return None


def build_plan(
    query: str,
    has_knowledge: bool,
    has_tables: bool = False,
) -> TaskPlan:
    """Create a bounded plan from supported intent patterns; never invent tools."""
    calculation = calculate_question(query)
    if calculation is not None:
        return TaskPlan(
            strategy="calculate",
            goal="Evaluate the requested arithmetic exactly.",
            steps=(
                PlanStep(
                    "step-1",
                    "calculator",
                    query,
                    "Parse and evaluate arithmetic.",
                ),
                PlanStep(
                    "verify",
                    "verify.calculation",
                    query,
                    "Validate the calculator result.",
                ),
            ),
        )

    if has_tables and re.search(
        r"\\b(average|mean|median|sum|total|maximum|max|highest|largest|"
        r"minimum|min|lowest|smallest|count|how many|summary|summarize|describe)\\b",
        query,
        flags=re.IGNORECASE,
    ):
        return TaskPlan(
            strategy="table",
            goal="Analyze local CSV data and verify the result.",
            steps=(
                PlanStep(
                    "step-1",
                    "table.analyze",
                    query,
                    "Compute the requested statistic from CSV rows.",
                ),
                PlanStep(
                    "verify",
                    "verify.table",
                    query,
                    "Check the result against the source table and row count.",
                ),
            ),
        )

    if has_knowledge:
        topics = _comparison_topics(query)
        if topics:
            first, second = topics
            return TaskPlan(
                strategy="compare",
                goal=f"Compare {first} with {second} using indexed sources.",
                steps=(
                    PlanStep(
                        "step-1",
                        "knowledge.search",
                        first,
                        f"Find evidence about {first}.",
                    ),
                    PlanStep(
                        "step-2",
                        "knowledge.search",
                        second,
                        f"Find evidence about {second}.",
                    ),
                    PlanStep(
                        "verify",
                        "verify.sources",
                        query,
                        "Check each excerpt and citation.",
                    ),
                ),
            )
        return TaskPlan(
            strategy="retrieve",
            goal="Find relevant evidence in the local knowledge base.",
            steps=(
                PlanStep(
                    "step-1",
                    "knowledge.search",
                    query,
                    "Retrieve relevant passages.",
                ),
                PlanStep(
                    "verify",
                    "verify.sources",
                    query,
                    "Check each excerpt and citation.",
                ),
            ),
        )

    return TaskPlan(
        strategy="language",
        goal="Answer using the neural language model.",
        steps=(
            PlanStep(
                "step-1",
                "neural.generate",
                query,
                "Generate an open-ended response.",
            ),
        ),
    )
