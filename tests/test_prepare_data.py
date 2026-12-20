from __future__ import annotations

from atlas_ai.prepare_data import curate_conversations, is_refusal_or_boilerplate


def test_refusal_filter_catches_synthetic_boilerplate() -> None:
    assert is_refusal_or_boilerplate("I don't have access to your personal files.")
    assert is_refusal_or_boilerplate("As an AI language model, I cannot do that.")
    assert not is_refusal_or_boilerplate("Photosynthesis converts light into chemical energy.")


def test_curate_conversations_filters_refusals_duplicates_and_long_messages() -> None:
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
                {"role": "user", "content": "Too long"},
                {"role": "assistant", "content": "x" * 200},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Short ok"},
                {"role": "assistant", "content": "Hi"},
            ]
        },
    ]

    kept, stats = curate_conversations(
        rows,
        filter_quality=True,
        max_message_chars=120,
        min_assistant_chars=10,
        deduplicate=True,
    )

    assert len(kept) == 1
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped_refusal"] == 1
    assert stats["dropped_length"] == 2
