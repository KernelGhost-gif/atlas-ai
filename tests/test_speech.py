from __future__ import annotations

from atlas_ai.speech import SpeechEngine, text_for_speech


def test_text_for_speech_cleans_markdown_code_and_citations() -> None:
    raw = (
        "## Answer\n\n"
        "Use `python -m atlas_ai.chat` [S1]. Here is code:\n\n"
        "```python\nprint('hello')\n```\n\n"
        "More info at https://example.com/docs and **bold** text.\n\n"
        "Sources:\n[S1] notes.md:1-4\n"
    )
    spoken = text_for_speech(raw)
    assert "```" not in spoken
    assert "print('hello')" not in spoken
    assert "code block omitted" in spoken
    assert "[S1]" not in spoken
    assert "notes.md" not in spoken
    assert "https://example.com" not in spoken
    assert "**" not in spoken
    assert "bold text" in spoken


def test_speech_engine_uses_stdin_safely_and_handles_blank_text() -> None:
    calls: list[tuple[list[str], str]] = []

    def fake_run(command: list[str], input_text: str, timeout: float) -> int:
        calls.append((command, input_text))
        return 0

    engine = SpeechEngine(backend="auto", rate=2, run_fn=fake_run)
    assert engine.speak("   ") is False
    assert calls == []

    if engine.available and engine.backend != "pyttsx3":
        payload = "Hello $(Write-Host pwned); 'test'"
        assert engine.speak(payload) is True
        assert len(calls) == 1
        cmd, stdin_text = calls[0]
        assert payload not in " ".join(cmd)
        assert stdin_text == payload
