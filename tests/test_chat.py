from atlas_ai.chat import _fit_prompt_history, make_prompt
from atlas_ai.tokenizer import SPECIAL_TOKENS, BPETokenizer


def test_make_prompt_honours_custom_system_instruction() -> None:
    prompt = make_prompt(
        [
            {"role": "system", "content": "You are Atlas in coding mode."},
            {"role": "user", "content": "Write a function."},
        ]
    )

    assert "You are Atlas in coding mode." in prompt
    assert SPECIAL_TOKENS[1] in prompt
    assert SPECIAL_TOKENS[2] in prompt
    assert SPECIAL_TOKENS[3] in prompt
    assert "helpful conversational AI" not in prompt


def test_prompt_fitting_keeps_system_and_latest_user_turn() -> None:
    tokenizer = BPETokenizer()
    tokenizer.fit(
        ["You are Atlas. " * 20, "Old question. " * 20, "Latest question. " * 20],
        vocab_size=320,
    )
    history = [
        {"role": "system", "content": "You are Atlas. " * 20},
        {"role": "user", "content": "Old question. " * 20},
        {"role": "assistant", "content": "Old answer. " * 20},
        {"role": "user", "content": "Latest question. " * 20},
    ]

    prompt_ids = _fit_prompt_history(history, tokenizer, block_size=36)
    prompt = tokenizer.decode(prompt_ids)

    assert len(prompt_ids) <= 36
    assert "Latest question." in prompt
    assert "You are Atlas." in prompt
