from pathlib import Path

import pytest

from atlas_ai.coding import (
    CodeWorkspace,
    build_coding_history,
    extract_code_block,
    is_code_request,
    requested_filename,
    validate_code_block,
)


def test_code_intent_requires_a_programming_action_and_artifact() -> None:
    assert is_code_request("Write a Python script that renames files.")
    assert is_code_request("Debug this JavaScript function.")
    assert not is_code_request("Explain what Python is.")
    assert not is_code_request("What is the difference between a class and an object?")


def test_coding_history_uses_specialized_system_instruction() -> None:
    history = [
        {"role": "user", "content": "I use Python."},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": "Write a function to add two numbers."},
    ]

    prepared = build_coding_history(history[-1]["content"], history)

    assert prepared[0]["role"] == "system"
    assert "software-engineering mode" in prepared[0]["content"]
    assert prepared[-1]["role"] == "user"
    assert "Write a function" in prepared[-1]["content"]
    assert prepared[-2]["content"] == "Understood."


def test_code_extraction_and_syntax_validation() -> None:
    block = extract_code_block(
        "Use this implementation:\n\n```python\ndef add(a, b):\n    return a + b\n```"
    )

    assert block is not None
    assert block.language == "python"
    assert validate_code_block(block) is None

    invalid = extract_code_block("```python\ndef broken(:\n    pass\n```")
    assert invalid is not None
    assert "syntax error" in (validate_code_block(invalid) or "").lower()


def test_requested_filename_requires_an_explicit_safe_extension() -> None:
    assert requested_filename("Create hello.py and include a main function.") == "hello.py"
    assert requested_filename("Save the code to src/tools/run.py.") == "src/tools/run.py"
    assert requested_filename("Write an explanation of this script.") is None
    assert requested_filename("Save it as notes.exe.") is None


def test_workspace_writes_under_root_and_protects_existing_files(tmp_path: Path) -> None:
    workspace = CodeWorkspace(tmp_path)
    output = workspace.save("nested/tool.py", "print('first')\n")
    assert output.read_text(encoding="utf-8") == "print('first')\n"

    with pytest.raises(FileExistsError):
        workspace.save("nested/tool.py", "print('second')\n")

    workspace.save("nested/tool.py", "print('second')\n", overwrite=True)
    assert output.read_text(encoding="utf-8") == "print('second')\n"

    with pytest.raises(ValueError):
        workspace.save("../outside.py", "print('unsafe')\n")


def test_workspace_rejects_windows_style_traversal(tmp_path: Path) -> None:
    workspace = CodeWorkspace(tmp_path)

    with pytest.raises(ValueError):
        workspace.save(r"..\\..\\outside.py", "print('unsafe')\\n")
