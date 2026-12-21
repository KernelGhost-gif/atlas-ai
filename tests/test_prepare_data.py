from __future__ import annotations

from atlas_ai.prepare_data import (
    curate_conversations,
    curate_pretrain_docs,
    is_refusal_or_boilerplate,
    is_unsolicited_poem,
    is_unsolicited_recipe,
    pretrain_row_to_text,
    row_to_messages,
)


def test_refusal_filter_catches_synthetic_boilerplate() -> None:
    assert is_refusal_or_boilerplate("I don't have access to your personal files.")
    assert is_refusal_or_boilerplate("I do not have that information.")
    assert is_refusal_or_boilerplate("As an AI language model, I cannot do that.")
    assert is_refusal_or_boilerplate("I am unable to answer that right now.")
    assert not is_refusal_or_boilerplate("Photosynthesis converts light into chemical energy.")


def test_row_to_messages_supports_dolly_and_alpaca_schemas() -> None:
    dolly = row_to_messages(
        {
            "instruction": "What is the capital of Japan?",
            "context": "",
            "response": "The capital of Japan is Tokyo.",
        }
    )
    alpaca = row_to_messages(
        {
            "instruction": "Reverse this word.",
            "input": "atlas",
            "output": "salta",
        }
    )
    assert dolly == [
        {"role": "user", "content": "What is the capital of Japan?"},
        {"role": "assistant", "content": "The capital of Japan is Tokyo."},
    ]
    assert alpaca[0]["content"] == "Reverse this word.\n\natlas"
    assert alpaca[1]["content"] == "salta"


def test_recipe_and_poem_filters_only_drop_unsolicited_content() -> None:
    recipe = "Ingredients:\n- 1 cup of water\n- 2 tablespoons olive oil"
    recipe_numbered = "Ingredients\n1. Flour\n2. Sugar\n3. Salt"
    assert is_unsolicited_recipe("Give three ways to save water.", recipe)
    assert is_unsolicited_recipe("Explain photosynthesis.", recipe_numbered)
    assert not is_unsolicited_recipe("Give me a simple soup recipe.", recipe)

    poem = (
        "Rain falls gently on the street\n"
        "Silver puddles at my feet\n"
        "Softly clouds begin to part\n"
        "Quiet peace fills up my heart"
    )
    assert is_unsolicited_poem("Introduce yourself in one sentence.", poem)
    assert not is_unsolicited_poem("Write a short poem about rain.", poem)


def test_curate_conversations_filters_refusals_duplicates_recipes_and_opener_cap() -> None:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "What is photosynthesis?"},
                {"role": "assistant", "content": "Plants convert sunlight into chemical energy."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "what is   photosynthesis?"},
                {"role": "assistant", "content": "Duplicate prompt should be dropped."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Tell me my bank balance."},
                {"role": "assistant", "content": "I don't have access to your bank account."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "How can I save water?"},
                {"role": "assistant", "content": "Ingredients:\n- 1 cup of water\n- salt"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Tell me about Mars."},
                {"role": "assistant", "content": "There is evidence of ancient rivers on Mars."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Tell me about Venus."},
                {"role": "assistant", "content": "There is a thick toxic atmosphere on Venus."},
            ]
        },
    ]

    kept, stats = curate_conversations(
        rows,
        limit=10,
        filter_quality=True,
        max_message_chars=180,
        min_assistant_chars=10,
        deduplicate=True,
        max_opener_fraction=0.1,
    )

    assert len(kept) == 2
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped_refusal"] == 1
    assert stats["dropped_recipe"] == 1
    assert stats["dropped_opener_cap"] == 1


def test_pretrain_curation_keeps_clean_facts_and_drops_stubs_and_disambiguation() -> None:
    article = (
        "Japan is an island country in East Asia. Its capital city is Tokyo, "
        "which is the largest metropolitan area in the world. People speak Japanese "
        "and the currency is the yen.\n\nReferences\n1. Some footnote."
    )
    rows = [
        {"title": "Japan", "text": article},
        {"title": "Japan", "text": article},
        {"title": "Mercury (disambiguation)", "text": "Mercury may refer to: " + "x " * 120},
        {"title": "Stub", "text": "Too short."},
    ]
    kept, stats = curate_pretrain_docs(rows, limit=10, max_chars=1800)
    assert len(kept) == 1
    assert "Tokyo" in kept[0]["text"]
    assert "References" not in kept[0]["text"]
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped"] == 2
    assert pretrain_row_to_text({"text": "Short."}) == ""

