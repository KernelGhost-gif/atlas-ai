"""Traceable tool-using agent for Atlas."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from atlas_ai.answering import attach_source_citations, build_grounded_history
from atlas_ai.coding import (
    CodeWorkspace,
    build_coding_history,
    extract_code_block,
    is_code_request,
    requested_filename,
    validate_code_block,
)
from atlas_ai.knowledge import KnowledgeBase, KnowledgeHit
from atlas_ai.planning import TaskPlan, build_plan, percentage_adjustment
from atlas_ai.tables import TableCatalog
from atlas_ai.tools import calculate_expression, calculate_question

_MONEY_PATTERNS = (
    re.compile(r"(?:₹|INR\b|Rs\.?)\s*([\d,]+(?:\.\d{1,2})?)", re.I),
    re.compile(
        r"\b(?:price|cost|fee|amount)\s*(?:is|of|:|=)?\s*"
        r"(?:₹|INR\b|Rs\.?)?\s*([\d,]+(?:\.\d{1,2})?)",
        re.I,
    ),
)


def _extract_monetary_amounts(text: str) -> set[float]:
    amounts: set[float] = set()
    for pattern in _MONEY_PATTERNS:
        for match in pattern.finditer(text):
            try:
                value = float(match.group(1).replace(",", ""))
            except ValueError:
                continue
            if value >= 0:
                amounts.add(value)
    return amounts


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
        table_catalog: TableCatalog | None = None,
        coding_workspace: CodeWorkspace | None = None,
    ) -> None:
        self.generator = generator
        self.knowledge_base = knowledge_base
        self.table_catalog = table_catalog
        self.coding_workspace = coding_workspace

    @staticmethod
    def _citation(hit: KnowledgeHit) -> str:
        return f"{hit.source}:{hit.start_line}-{hit.end_line}"

    @staticmethod
    def _verify_hits(hits: list[KnowledgeHit]) -> None:
        for hit in hits:
            unsafe_source = (
                not hit.source
                or hit.source.startswith("/")
                or ".." in hit.source.replace("\\", "/").split("/")
            )
            invalid_lines = hit.start_line < 1 or hit.end_line < hit.start_line
            if unsafe_source or invalid_lines or not hit.text.strip():
                raise ValueError("A retrieved passage failed source validation.")

    @staticmethod
    def _render_passage(hit: KnowledgeHit) -> str:
        excerpt = hit.text.strip()
        if len(excerpt) > 700:
            excerpt = excerpt[:697].rsplit(" ", 1)[0] + "..."
        return f'"{excerpt}"\nSource: {AtlasAgent._citation(hit)}'

    def _run_comparison(
        self,
        plan: TaskPlan,
        history: list[dict[str, str]],
    ) -> AgentResult:
        assert self.knowledge_base is not None
        observations: list[tuple[str, list[KnowledgeHit]]] = []
        all_sources: list[str] = []
        trace: list[StepTrace] = []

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

        if not any(hits for _, hits in observations):
            trace.append(
                StepTrace(
                    "fallback",
                    "neural.generate",
                    "used",
                    "No matching local evidence was found.",
                )
            )
            return AgentResult(
                self.generator(history),
                plan=plan,
                trace=tuple(trace),
            )

        labelled_sources: dict[str, str] = {}
        evidence_sections: list[str] = []
        for topic, hits in observations:
            evidence_sections.append(f"Topic: {topic}")
            for hit in hits:
                citation = self._citation(hit)
                label = next(
                    (
                        existing_label
                        for existing_label, existing_source in labelled_sources.items()
                        if existing_source == citation
                    ),
                    None,
                )
                if label is None:
                    label = f"S{len(labelled_sources) + 1}"
                    labelled_sources[label] = citation
                excerpt = hit.text.strip()
                if len(excerpt) > 420:
                    excerpt = excerpt[:417].rsplit(" ", 1)[0] + "..."
                evidence_sections.append(f"[{label}] {excerpt}")

        latest_query = next(
            (
                item.get("content", "")
                for item in reversed(history)
                if item.get("role") == "user"
            ),
            plan.goal,
        )
        grounded_history = build_grounded_history(
            latest_query,
            history,
            "\n".join(evidence_sections),
            objective=plan.goal,
        )
        answer = attach_source_citations(
            self.generator(grounded_history),
            labelled_sources,
        )

        missing_topics = [topic for topic, hits in observations if not hits]
        if missing_topics:
            answer += (
                "\n\nThis comparison is incomplete: the index did not provide enough "
                "evidence for " + ", ".join(missing_topics) + "."
            )
            verification_status = "partial"
        else:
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
            answer,
            tool_name="knowledge.compare",
            sources=tuple(all_sources),
            plan=plan,
            trace=tuple(trace),
        )

    def _run_retrieval(
        self,
        query: str,
        plan: TaskPlan,
        history: list[dict[str, str]],
    ) -> AgentResult:
        assert self.knowledge_base is not None
        hits = self.knowledge_base.search(
            query,
            top_k=3,
            min_coverage=0.25,
        )
        self._verify_hits(hits)
        trace = [
            StepTrace(
                "step-1",
                "knowledge.search",
                "success" if hits else "no_evidence",
                f"{len(hits)} relevant passage(s) retrieved.",
            )
        ]
        if not hits:
            rate = percentage_adjustment(query)
            if rate is not None:
                trace.append(
                    StepTrace(
                        "step-2",
                        "calculator.percentage",
                        "skipped",
                        "No cited source value was found; no calculation was attempted.",
                    )
                )
                return AgentResult(
                    "No matching source passage was found, so I cannot calculate "
                    "a tax-adjusted amount from your notes.",
                    tool_name="knowledge.search",
                    plan=plan,
                    trace=tuple(trace),
                )
            trace.append(
                StepTrace(
                    "fallback",
                    "neural.generate",
                    "used",
                    "No sufficiently relevant local evidence was found.",
                )
            )
            return AgentResult(
                self.generator(history),
                plan=plan,
                trace=tuple(trace),
            )

        sources: list[str] = []
        labelled_sources: dict[str, str] = {}
        evidence_sections: list[str] = []
        monetary_amounts: set[float] = set()
        for hit in hits:
            citation = self._citation(hit)
            if citation not in sources:
                sources.append(citation)
                label = f"S{len(labelled_sources) + 1}"
                labelled_sources[label] = citation
            else:
                label = next(
                    key for key, value in labelled_sources.items() if value == citation
                )
            excerpt = hit.text.strip()
            if len(excerpt) > 420:
                excerpt = excerpt[:417].rsplit(" ", 1)[0] + "..."
            evidence_sections.append(f"[{label}] {excerpt}")
            monetary_amounts.update(_extract_monetary_amounts(hit.text))

        grounded_history = build_grounded_history(
            query,
            history,
            "\n\n".join(evidence_sections),
            objective="Answer the question from the indexed documents and be explicit "
            "about any information those documents do not contain.",
        )
        synthesized = self.generator(grounded_history)
        sections = [
            attach_source_citations(synthesized, labelled_sources)
        ]
        rate = percentage_adjustment(query)
        tool_name = "knowledge.search"
        if rate is not None:
            if len(monetary_amounts) == 1:
                base_amount = next(iter(monetary_amounts))
                adjusted = calculate_expression(
                    f"({base_amount}) * (1 + ({rate}) / 100)"
                )
                formatted = (
                    f"{int(adjusted):,}"
                    if float(adjusted).is_integer()
                    else f"{adjusted:,.2f}"
                )
                sections.append(f"\nIncluding {rate:g}% tax/GST: {formatted}")
                trace.append(
                    StepTrace(
                        "step-2",
                        "calculator.percentage",
                        "success",
                        "Applied the percentage to one uniquely identified source amount.",
                    )
                )
                tool_name = "knowledge.search+calculator"
            elif not monetary_amounts:
                sections.append(
                    "\nI could not identify a clearly labelled monetary amount, "
                    "so I did not apply the percentage."
                )
                trace.append(
                    StepTrace(
                        "step-2",
                        "calculator.percentage",
                        "needs_clarification",
                        "No unambiguous monetary amount was found in the retrieved passages.",
                    )
                )
            else:
                possible = ", ".join(
                    f"{value:,.2f}".rstrip("0").rstrip(".")
                    for value in sorted(monetary_amounts)
                )
                sections.append(
                    "\nI found multiple possible base amounts ("
                    + possible
                    + "); I did not guess which one to use."
                )
                trace.append(
                    StepTrace(
                        "step-2",
                        "calculator.percentage",
                        "needs_clarification",
                        "Multiple distinct monetary amounts were found.",
                    )
                )

        trace.append(
            StepTrace(
                "verify",
                "verify.sources",
                "passed",
                f"Validated {len(sources)} source citation(s).",
            )
        )
        return AgentResult(
            "\n".join(sections),
            tool_name=tool_name,
            sources=tuple(sources),
            plan=plan,
            trace=tuple(trace),
        )

    def _run_coding(
        self,
        query: str,
        history: list[dict[str, str]],
    ) -> AgentResult:
        coding_history = build_coding_history(query, history)
        answer = self.generator(coding_history).strip()
        block = extract_code_block(answer)
        trace: list[StepTrace] = [
            StepTrace(
                "step-1",
                "coding.generate",
                "success" if block else "no_code_block",
                "Generated a coding-focused response using the model.",
            )
        ]

        validation_error = validate_code_block(block) if block else None
        if block and validation_error:
            trace.append(
                StepTrace(
                    "step-2",
                    "coding.validate",
                    "failed",
                    validation_error,
                )
            )
            repair_history = [
                *coding_history[:-1],
                {
                    "role": "user",
                    "content": (
                        f"Your previous code had this syntax error: {validation_error}\n"
                        "Correct the implementation. Return the complete corrected code "
                        "in one fenced block and do not claim it was executed."
                    ),
                },
            ]
            repaired = self.generator(repair_history).strip()
            repaired_block = extract_code_block(repaired)
            repaired_error = (
                validate_code_block(repaired_block) if repaired_block else
                "The repair response did not contain a fenced code block."
            )
            if repaired_block and not repaired_error:
                answer = repaired
                block = repaired_block
                validation_error = None
                trace.append(
                    StepTrace(
                        "step-3",
                        "coding.validate",
                        "passed",
                        "The corrected code passed syntax validation.",
                    )
                )
            else:
                validation_error = repaired_error
                answer = repaired or answer
                trace.append(
                    StepTrace(
                        "step-3",
                        "coding.validate",
                        "failed",
                        repaired_error,
                    )
                )
        elif block:
            supported = block.language in {"python", "py", "json"}
            trace.append(
                StepTrace(
                    "step-2",
                    "coding.validate",
                    "passed" if supported else "not_available",
                    (
                        "The code block passed syntax validation."
                        if supported
                        else (
                            "No syntax parser is configured for "
                            f"{block.language or 'this language'}."
                        )
                    ),
                )
            )

        filename = requested_filename(query)
        if filename:
            if self.coding_workspace is None:
                answer += (
                    "\n\nNo file was written. Start Atlas with --workspace PATH "
                    "to enable explicit file creation."
                )
                trace.append(
                    StepTrace(
                        "save",
                        "coding.workspace",
                        "not_configured",
                        "No workspace was configured; generated code remains in the response.",
                    )
                )
            elif block and validation_error is None:
                overwrite = bool(re.search(r"\b(overwrite|replace)\b", query, re.I))
                try:
                    saved = self.coding_workspace.save(
                        filename,
                        block.source,
                        overwrite=overwrite,
                    )
                except (OSError, ValueError) as exc:
                    answer += f"\n\nFile was not saved: {exc}"
                    trace.append(
                        StepTrace(
                            "save",
                            "coding.workspace",
                            "failed",
                            str(exc),
                        )
                    )
                else:
                    relative = saved.relative_to(self.coding_workspace.root).as_posix()
                    answer += f"\n\nSaved generated code to: {relative}."
                    trace.append(
                        StepTrace(
                            "save",
                            "coding.workspace",
                            "success",
                            f"Saved {relative}; code was not executed.",
                        )
                    )
            else:
                answer += (
                    "\n\nNo file was written because the response did not pass "
                    "syntax validation."
                )
                trace.append(
                    StepTrace(
                        "save",
                        "coding.workspace",
                        "skipped",
                        "A fenced, syntax-valid code block is required before writing a file.",
                    )
                )

        return AgentResult(
            answer or "Atlas could not generate a code response.",
            tool_name="coding.generate",
            trace=tuple(trace),
        )

    def respond(
        self,
        query: str,
        history: list[dict[str, str]],
    ) -> AgentResult:
        if is_code_request(query):
            return self._run_coding(query, history)

        plan = build_plan(
            query,
            self.knowledge_base is not None,
            self.table_catalog is not None,
        )
        if plan.strategy == "calculate":
            calculation = calculate_question(query)
            if calculation is None:
                return AgentResult(
                    self.generator(history),
                    plan=plan,
                    trace=(
                        StepTrace(
                            "step-1",
                            "calculator",
                            "not_applicable",
                            "No arithmetic expression was found.",
                        ),
                    ),
                )
            return AgentResult(
                calculation,
                tool_name="calculator",
                plan=plan,
                trace=(
                    StepTrace(
                        "step-1",
                        "calculator",
                        "success",
                        "Expression evaluated by the restricted AST calculator.",
                    ),
                    StepTrace(
                        "verify",
                        "verify.calculation",
                        "passed",
                        "Result came from deterministic arithmetic evaluation.",
                    ),
                ),
            )

        if plan.strategy == "table" and self.table_catalog is not None:
            table_result = self.table_catalog.analyze(query)
            if table_result is not None:
                status = (
                    "success"
                    if table_result.rows_used > 0
                    else "needs_clarification"
                )
                trace = [
                    StepTrace(
                        "step-1",
                        "table.analyze",
                        status,
                        f"{table_result.operation} on {table_result.source}; "
                        f"{table_result.rows_used:,} row(s) used.",
                    )
                ]
                answer = table_result.answer
                rate = percentage_adjustment(query)
                if rate is not None and table_result.value is not None:
                    adjusted = calculate_expression(
                        f"({table_result.value}) * (1 + ({rate}) / 100)"
                    )
                    formatted = (
                        f"{int(adjusted):,}"
                        if float(adjusted).is_integer()
                        else f"{adjusted:,.2f}"
                    )
                    answer += f"\nIncluding {rate:g}% tax/GST: {formatted}"
                    trace.append(
                        StepTrace(
                            "step-2",
                            "calculator.percentage",
                            "success",
                            f"Applied a {rate:g}% increase using deterministic arithmetic.",
                        )
                    )
                elif rate is not None:
                    trace.append(
                        StepTrace(
                            "step-2",
                            "calculator.percentage",
                            "skipped",
                            "The table operation did not produce one numeric result.",
                        )
                    )
                trace.append(
                    StepTrace(
                        "verify",
                        "verify.table",
                        "passed" if status == "success" else "partial",
                        "Result was calculated from the loaded CSV rows.",
                    )
                )
                return AgentResult(
                    answer,
                    tool_name="table.analyze",
                    sources=(table_result.source,),
                    plan=plan,
                    trace=tuple(trace),
                )
            return AgentResult(
                self.generator(history),
                plan=plan,
                trace=(
                    StepTrace(
                        "fallback",
                        "neural.generate",
                        "used",
                        "No supported table operation or unambiguous dataset was found.",
                    ),
                ),
            )

        if plan.strategy == "compare" and self.knowledge_base is not None:
            return self._run_comparison(plan, history)

        if plan.strategy == "retrieve" and self.knowledge_base is not None:
            return self._run_retrieval(query, plan, history)

        return AgentResult(
            self.generator(history),
            plan=plan,
            trace=(
                StepTrace(
                    "step-1",
                    "neural.generate",
                    "used",
                    "No deterministic tool matched this request.",
                ),
            ),
        )
