"""Tool-augmented runtime for Atlas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atlas_ai.knowledge import KnowledgeBase
from atlas_ai.tools import calculate_question


@dataclass(frozen=True)
class AgentResult:
    answer: str
    tool_name: str | None = None
    sources: tuple[str, ...] = ()


class AtlasAgent:
    """Route requests to exact tools before using the language model."""

    def __init__(
        self,
        generator: Callable[[list[dict[str, str]]], str],
        knowledge_base: KnowledgeBase | None = None,
    ) -> None:
        self.generator = generator
        self.knowledge_base = knowledge_base

    def respond(
        self,
        query: str,
        history: list[dict[str, str]],
    ) -> AgentResult:
        calculation = calculate_question(query)
        if calculation is not None:
            return AgentResult(calculation, tool_name="calculator")

        if self.knowledge_base is not None:
            hits = self.knowledge_base.search(query, top_k=2)
            if hits:
                sections = [
                    "I found relevant passages in your local knowledge base:"
                ]
                sources: list[str] = []
                for hit in hits:
                    source = f"{hit.source}:{hit.start_line}-{hit.end_line}"
                    sources.append(source)
                    excerpt = hit.text.strip()
                    if len(excerpt) > 700:
                        excerpt = excerpt[:697].rsplit(" ", 1)[0] + "..."
                    sections.append(f'\n"{excerpt}"\nSource: {source}')
                sections.append(
                    "\nThese excerpts are retrieved source material; check the "
                    "cited document for full context."
                )
                return AgentResult(
                    "\n".join(sections),
                    tool_name="knowledge.search",
                    sources=tuple(sources),
                )

        return AgentResult(self.generator(history))
