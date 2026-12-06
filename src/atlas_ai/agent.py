"""Traceable tool-using agent for Atlas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atlas_ai.knowledge import KnowledgeBase, KnowledgeHit
from atlas_ai.planning import TaskPlan, build_plan
from atlas_ai.tools import calculate_question


@dataclass(frozen=True)
class StepTrace:
    step_id: str
    tool_name: str
    status: str
    detail: str


@dataclass(frozen=True)
class AgentResult:
    answer: str
    tool_name: str | None = None
    sources: tuple[str, ...] = ()
    plan: TaskPlan | None = None
    trace: tuple[StepTrace, ...] = ()


class AtlasAgent:
    """Execute a bounded plan, verify tool observations, and fall back to the model."""

    def __init__(
        self,
        generator: Callable[[list[dict[str, str]]], str],
        knowledge_base: KnowledgeBase | None = None,
    ) -> None:
        self.generator = generator
        self.knowledge_base = knowledge_base

    @staticmethod
    def _citation(hit: KnowledgeHit) -> str:
        return f"{hit.source}:{hit.start_line}-{hit.end_line}"

    @staticmethod
    def _verify_hits(hits: list[KnowledgeHit]) -> None:
        for hit in hits:
            if (
                not hit.source
                or hit.source.startswith("/")
                or ".." in hit.source.replace("\\", "/").split("/")
                or hit.start_line < 1
                or hit.end_line < hit.start_line
                or not hit.text.strip()
            ):
                raise ValueError("A retrieved passage failed source validation.")

    @staticmethod
    def _render_passage(hit: KnowledgeHit) -> str:
        excerpt = hit.text.strip()
        if len(excerpt) > 700:
            excerpt = excerpt[:697].rsplit(" ", 1)[0] + "..."
        return f'"{excerpt}"\nSource: {AtlasAgent._citation(hit)}'

    def respond(
        self,
        query: str,
        history: list[dict[str, str]],
    ) -> AgentResult:
        plan = build_plan(query, self.knowledge_base is not None)
        trace: list[StepTrace] = []

        if plan.strategy == "calculate":
            calculation = calculate_question(query)
            if calculation is None:
                trace.append(
                    StepTrace("step-1", "calculator", "not_applicable", "No expression found.")
                )
                return AgentResult(self.generator(history), plan=plan, trace=tuple(trace))
            trace.append(
                StepTrace("step-1", "calculator", "success", "Expression evaluated by the restricted AST calculator.")
            )
            trace.append(
                StepTrace("verify", "verify.calculation", "passed", "Result came from deterministic arithmetic evaluation.")
            )
            return AgentResult(
                calculation,
                tool_name="calculator",
                plan=plan,
                trace=tuple(trace),
            )

        if plan.strategy == "compare" and self.knowledge_base is not None:
            observations: list[tuple[str, list[KnowledgeHit]]] = []
            all_sources: list[str] = []
            for step in plan.steps:
                if step.tool != "knowledge.search":
                    continue
                hits = self.knowledge_base.search(
                    step.query,
                    top_k=2,
                    min_coverage=0.25,
                )
                self._verify_hits(hits)
                observations.append((step.query, hits))
                for hit in hits:
                    citation = self._citation(hit)
                    if citation not in all_sources:
                        all_sources.append(citation)
                trace.append(
                    StepTrace(
                        step.step_id,
                        step.tool,
                        "success" if hits else "no_evidence",
                        f"{len(hits)} relevant passage(s) for {step.query!r}.",
                    )
                )

            populated = [(topic, hits) for topic, hits in observations if hits]
            if not populated:
                trace.append(
                    StepTrace("fallback", "neural.generate", "used", "No matching local evidence was found.")
                )
                return AgentResult(
                    self.generator(history),
                    plan=plan,
                    trace=tuple(trace),
                )

            sections = ["Comparison based on your indexed documents:"]
            missing_topics = [topic for topic, hits in observations if not hits]
            for topic, hits in observations:
                sections.append(f"\n**{topic}**")
                if not hits:
                    sections.append("No sufficiently relevant passage was found in the indexed documents.")
                    continue
                for hit in hits:
                    sections.append(self._render_passage(hit))
            if missing_topics:
                sections.append(
                    "\nThis comparison is incomplete: the index did not provide enough "
                    "evidence for " + ", ".join(missing_topics) + "."
                )
                verification_status = "partial"
            else:
                sections.append(
                    "\nBoth topics have retrieved evidence. Compare the cited passages "
                    "rather than treating the excerpts as a complete account."
                )
                verification_status = "passed"
            trace.append(
                StepTrace(
                    "verify",
                    "verify.sources",
                    verification_status,
                    f"Validated {len(all_sources)} source citation(s).",
                )
            )
            return AgentResult(
                "\n".join(sections),
                tool_name="knowledge.compare",
                sources=tuple(all_sources),
                plan=plan,
                trace=tuple(trace),
            )

        if plan.strategy == "retrieve" and self.knowledge_base is not None:
            hits = self.knowledge_base.search(
                query,
                top_k=3,
                min_coverage=0.25,
            )
            self._verify_hits(hits)
            trace.append(
                StepTrace(
                    "step-1",
                    "knowledge.search",
                    "success" if hits else "no_evidence",
                    f"{len(hits)} relevant passage(s) retrieved.",
                )
            )
            if hits:
                sections = ["Relevant passages from your local knowledge base:"]
                sources = []
                for hit in hits:
                    citation = self._citation(hit)
                    if citation not in sources:
                        sources.append(citation)
                    sections.append(self._render_passage(hit))
                trace.append(
                    StepTrace("verify", "verify.sources", "passed", f"Validated {len(sources)} source citation(s).")
                )
                return AgentResult(
                    "\n".join(sections),
                    tool_name="knowledge.search",
                    sources=tuple(sources),
                    plan=plan,
                    trace=tuple(trace),
                )
            trace.append(
                StepTrace("fallback", "neural.generate", "used", "No sufficiently relevant local evidence was found.")
            )

        return AgentResult(
            self.generator(history),
            plan=plan,
            trace=tuple(trace),
        )
