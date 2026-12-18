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
        if any("Retrieved evidence" in item.get("content", "") for item in history):
            return "Plants use sunlight to make glucose through photosynthesis."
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
    assert "Sources:" in retrieval_result.answer
    assert len(generator_calls) == 1
    assert "[S1]" in generator_calls[0][-1]["content"]

    fallback = agent.respond(
        "Tell me a joke.",
        [{"role": "user", "content": "Tell me a joke."}],
    )
    assert fallback.tool_name is None
    assert fallback.answer == "neural fallback"
    assert len(generator_calls) == 2


def test_multi_step_comparison_researches_both_topics_and_returns_trace(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "energy.md").write_text(
        "# Solar energy\\n"
        "Solar panels convert sunlight into electricity. Solar output depends on daylight.\\n"
        "# Wind energy\\n"
        "Wind turbines convert moving air into electricity. Wind output depends on wind speed.\\n",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)
    def generator(history: list[dict[str, str]]) -> str:
        assert "Solar energy" in history[-1]["content"]
        assert "Wind energy" in history[-1]["content"]
        return "Solar energy uses sunlight; wind energy uses moving air."

    agent = AtlasAgent(generator, knowledge)

    result = agent.respond(
        "Compare solar energy and wind energy based on my notes.",
        [{"role": "user", "content": "Compare solar energy and wind energy based on my notes."}],
    )

    assert result.tool_name == "knowledge.compare"
    assert result.plan is not None
    assert result.plan.strategy == "compare"
    assert len([step for step in result.trace if step.tool_name == "knowledge.search"]) == 2
    assert "Solar energy uses sunlight" in result.answer
    assert "Sources:" in result.answer
    assert len(result.sources) == 1
    assert result.trace[-1].status == "passed"


def test_comparison_reports_missing_evidence_instead_of_inventing_it(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "solar.md").write_text(
        "Solar panels convert sunlight into electricity.",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)
    agent = AtlasAgent(lambda history: "model fallback", knowledge)

    result = agent.respond(
        "Compare solar panels and wind turbines.",
        [{"role": "user", "content": "Compare solar panels and wind turbines."}],
    )

    assert result.tool_name == "knowledge.compare"
    assert "comparison is incomplete" in result.answer.lower()
    assert "Sources:" in result.answer
    assert any(step.status == "no_evidence" for step in result.trace)
    assert result.trace[-1].status == "partial"


def test_irrelevant_knowledge_query_falls_back_to_neural_model(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "science.md").write_text(
        "Photosynthesis is the process plants use to make glucose.",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)
    agent = AtlasAgent(lambda history: "neural answer", knowledge)

    result = agent.respond(
        "Tell me a joke about a penguin.",
        [{"role": "user", "content": "Tell me a joke about a penguin."}],
    )

    assert result.tool_name is None
    assert result.answer == "neural answer"
    assert result.trace[0].status == "no_evidence"
    assert result.trace[-1].tool_name == "neural.generate"



def test_knowledge_search_can_reject_low_coverage_matches(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "plants.md").write_text(
        "Plants use sunlight for photosynthesis and make glucose.",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)

    loose = knowledge.search("plants sunlight photosynthesis chlorophyll", min_coverage=0.5)
    strict = knowledge.search("plants sunlight photosynthesis chlorophyll", min_coverage=1.0)

    assert loose
    assert not strict
    assert loose[0].coverage == 0.75



def test_table_analyzer_computes_exact_statistics_and_grouped_averages(
    tmp_path: Path,
) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "exam_scores.csv").write_text(
        "student,subject,marks\n"
        "Asha,Math,90\n"
        "Ravi,Math,70\n"
        "Asha,Science,80\n"
        "Ravi,Science,100\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)

    average = catalog.analyze("What is the average marks?")
    grouped = catalog.analyze("Calculate average marks by subject.")
    total = catalog.analyze("What is the total marks?")

    assert average is not None
    assert "Average marks in exam_scores.csv: 85" in average.answer
    assert average.rows_used == 4
    assert grouped is not None
    assert "Math: 80" in grouped.answer
    assert "Science: 90" in grouped.answer
    assert total is not None
    assert "Total marks in exam_scores.csv: 340" in total.answer


def test_table_analyzer_requires_column_when_multiple_numeric_columns_exist(
    tmp_path: Path,
) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "budget.csv").write_text(
        "department,budget,actual\n"
        "A,100,90\n"
        "B,200,210\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)

    result = catalog.analyze("What is the average?")

    assert result is not None
    assert "Please specify which numeric column" in result.answer


def test_agent_routes_csv_analysis_before_neural_generation(tmp_path: Path) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "sales.csv").write_text(
        "item,revenue\n"
        "A,100\n"
        "B,200\n"
        "C,300\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)
    generator_calls: list[list[dict[str, str]]] = []
    agent = AtlasAgent(
        lambda history: generator_calls.append(history) or "neural fallback",
        table_catalog=catalog,
    )

    result = agent.respond(
        "What is the average revenue?",
        [{"role": "user", "content": "What is the average revenue?"}],
    )

    assert result.tool_name == "table.analyze"
    assert "Average revenue in sales.csv: 200" in result.answer
    assert result.trace[-1].status == "passed"
    assert not generator_calls



def test_table_planner_routes_analytics_to_table_tool() -> None:
    from atlas_ai.planning import build_plan

    plan = build_plan("What is the average revenue?", False, True)

    assert plan.strategy == "table"
    assert plan.steps[0].tool == "table.analyze"


def test_table_filter_and_tax_calculation_are_sequential_and_auditable(
    tmp_path: Path,
) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "sales.csv").write_text(
        "item,region,revenue\n"
        "A,South,100\n"
        "B,South,200\n"
        "C,North,900\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)
    agent = AtlasAgent(lambda history: "model fallback", table_catalog=catalog)

    result = agent.respond(
        "What is the average revenue where region is South including 18% GST?",
        [{
            "role": "user",
            "content": (
                "What is the average revenue where region is South "
                "including 18% GST?"
            ),
        }],
    )

    assert result.tool_name == "table.analyze"
    assert "Average revenue in sales.csv: 150" in result.answer
    assert "Including 18% tax/GST: 177" in result.answer
    assert result.trace[0].tool_name == "table.analyze"
    assert result.trace[1].tool_name == "calculator.percentage"
    assert result.trace[-1].status == "passed"


def test_table_filter_reports_zero_matches_without_making_up_a_result(
    tmp_path: Path,
) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "sales.csv").write_text(
        "region,revenue\n"
        "South,100\n"
        "North,200\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)

    result = catalog.analyze("What is the average revenue where region is West?")

    assert result is not None
    assert "No rows" in result.answer
    assert result.value is None


def test_multiple_csv_tables_require_an_unambiguous_filename_match(
    tmp_path: Path,
) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "sales.csv").write_text(
        "revenue\n100\n200\n",
        encoding="utf-8",
    )
    (data / "expenses.csv").write_text(
        "cost\n10\n20\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)

    result = catalog.analyze("What is the average revenue in sales?")

    assert result is not None
    assert result.source == "sales.csv"
    assert result.value == 150



def test_table_filter_handles_quoted_values_and_combines_with_grouping(
    tmp_path: Path,
) -> None:
    from atlas_ai.tables import TableCatalog

    data = tmp_path / "tables"
    data.mkdir()
    (data / "orders.csv").write_text(
        "region,category,revenue\n"
        "South,Food,100\n"
        "South,Travel,300\n"
        "North,Food,1000\n",
        encoding="utf-8",
    )
    catalog = TableCatalog.from_directory(data)

    result = catalog.analyze(
        'What is the total revenue where region is "South" by category?'
    )

    assert result is not None
    assert result.filter_applied == "region = South"
    assert "Food: 100" in result.answer
    assert "Travel: 300" in result.answer
    assert "1000" not in result.answer



def test_knowledge_price_is_retrieved_then_tax_is_calculated_with_citation(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "workshop.md").write_text(
        "The workshop fee is ₹2,500 per participant.",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)
    agent = AtlasAgent(lambda history: "model fallback", knowledge)

    query = "Find the workshop fee in my notes and add 18% GST."
    result = agent.respond(query, [{"role": "user", "content": query}])

    assert result.tool_name == "knowledge.search+calculator"
    assert "Including 18% tax/GST: 2,950" in result.answer
    assert result.sources == ("workshop.md:1-1",)
    assert result.trace[1].tool_name == "calculator.percentage"
    assert result.trace[1].status == "success"


def test_knowledge_price_calculation_refuses_multiple_base_amounts(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "workshop.md").write_text(
        "Workshop fee is ₹2,500. Early bird price is ₹2,000.",
        encoding="utf-8",
    )
    knowledge = KnowledgeBase.from_directory(docs)
    agent = AtlasAgent(lambda history: "model fallback", knowledge)

    query = "Find the workshop fee in my notes and add 18% GST."
    result = agent.respond(query, [{"role": "user", "content": query}])

    assert result.tool_name == "knowledge.search"
    assert "multiple possible base amounts" in result.answer.lower()
    assert result.trace[1].status == "needs_clarification"
    assert "Including 18% tax/GST" not in result.answer



def test_agent_routes_code_requests_and_saves_only_explicit_valid_files(
    tmp_path: Path,
) -> None:
    from atlas_ai.coding import CodeWorkspace

    query = (
        "Write a Python script that prints 2 + 2 and save it as tools/add.py."
    )
    calls: list[list[dict[str, str]]] = []

    def generator(history: list[dict[str, str]]) -> str:
        calls.append(history)
        return "A minimal implementation:\n\n```python\nprint(2 + 2)\n```"

    agent = AtlasAgent(
        generator,
        coding_workspace=CodeWorkspace(tmp_path),
    )
    result = agent.respond(query, [{"role": "user", "content": query}])

    output = tmp_path / "tools" / "add.py"
    assert result.tool_name == "coding.generate"
    assert output.read_text(encoding="utf-8") == "print(2 + 2)\n"
    assert "Saved generated code" in result.answer
    assert result.trace[-1].status == "success"
    assert calls[0][0]["role"] == "system"
    assert "software-engineering mode" in calls[0][0]["content"]

def test_knowledge_index_ignores_symlinks_outside_selected_directory(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    outside = tmp_path / "private.md"
    outside.write_text(
        "classified orchid protocol sentinel",
        encoding="utf-8",
    )
    (docs / "external.md").symlink_to(outside)
    (docs / "local.md").write_text(
        "Local notes describe ordinary garden plants.",
        encoding="utf-8",
    )

    knowledge = KnowledgeBase.from_directory(docs)

    assert {chunk.source for chunk in knowledge.chunks} == {"local.md"}
    assert knowledge.search("classified orchid protocol sentinel") == []
