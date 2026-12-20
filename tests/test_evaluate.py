from __future__ import annotations

import pytest

from atlas_ai.evaluate import (
    BENCHMARK,
    DEFAULT_MINIMUM_PASSES,
    repetition_metrics,
    score_answers,
)


def test_benchmark_passes_when_all_expected_answers_are_present() -> None:
    answers = {
        "exact_instruction_copy": "ORCHID-731",
        "basic_arithmetic": "4",
        "basic_geography": "Paris",
        "basic_science": "Photosynthesis",
        "numeric_comparison": "8",
    }

    report = score_answers(answers)

    assert report["benchmark_version"] == 1
    assert report["passed"] == 5
    assert report["total"] == 5
    assert report["score"] == 1.0
    assert report["minimum_passes"] == DEFAULT_MINIMUM_PASSES
    assert report["promotion_eligible"] is True
    assert all(item["passed"] for item in report["cases"])


def test_benchmark_keeps_failed_answers_and_requires_threshold() -> None:
    answers = {
        "exact_instruction_copy": "ORCHID-731",
        "basic_arithmetic": "The answer is 42.",
        "basic_geography": "Paris",
        "basic_science": "Plants make food from sunlight.",
        "numeric_comparison": "5",
    }

    report = score_answers(answers, minimum_passes=3)

    assert report["passed"] == 2
    assert report["promotion_eligible"] is False
    failures = {item["name"]: item for item in report["cases"] if not item["passed"]}
    assert failures["basic_arithmetic"]["answer"] == "The answer is 42."
    assert failures["numeric_comparison"]["expected"] == "8 as a standalone number"


def test_benchmark_does_not_accept_partial_word_or_embedded_digits() -> None:
    answers = {
        "exact_instruction_copy": "ORCHID-7310",
        "basic_arithmetic": "42",
        "basic_geography": "Parisian",
        "basic_science": "photo synthesis",
        "numeric_comparison": "18",
    }

    report = score_answers(answers)

    assert report["passed"] == 0
    assert report["promotion_eligible"] is False


def test_benchmark_treats_missing_or_empty_answers_as_failures() -> None:
    report = score_answers(
        {
            "exact_instruction_copy": "",
            "basic_arithmetic": "   ",
        }
    )

    assert report["passed"] == 0
    assert all(not item["passed"] for item in report["cases"])


@pytest.mark.parametrize("minimum_passes", [-1, len(BENCHMARK) + 1])
def test_benchmark_rejects_invalid_promotion_threshold(minimum_passes: int) -> None:
    with pytest.raises(ValueError, match="minimum_passes"):
        score_answers({}, minimum_passes=minimum_passes)


def test_benchmark_can_be_run_without_a_promotion_threshold() -> None:
    report = score_answers({}, minimum_passes=0)

    assert report["passed"] == 0
    assert report["promotion_eligible"] is True


def test_repetition_metrics_detects_loops_vs_diverse_text() -> None:
    looping = repetition_metrics(["atomic atomic atomic atomic atomic atomic"])
    diverse = repetition_metrics(["The quick brown fox jumps over a lazy dog."])
    assert looping["repeat_3gram_rate"] > 0.5
    assert diverse["repeat_3gram_rate"] == 0.0
    assert diverse["distinct_2"] == 1.0


def test_repetition_metrics_detects_cross_prompt_opener_collapse() -> None:
    collapsed = repetition_metrics(
        [
            "There is not have a tree.",
            "There is not have a planet.",
            "There is not have a river.",
            "Paris is the capital of France.",
        ]
    )
    assert collapsed["opener_diversity"] == 0.5
    assert "there is not" in collapsed["top_repeated_opener"]


