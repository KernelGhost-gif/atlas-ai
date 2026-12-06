"""Code-generation intent, validation and explicit workspace writes for Atlas."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

CODE_SYSTEM_PROMPT = (
    "You are Atlas in software-engineering mode. Solve the requested programming task, "
    "not merely describe how to solve it. Return complete, runnable code in a fenced code "
    "block with the correct language label. Prefer a small, maintainable implementation, "
    "clear names, sensible error handling and the standard library where practical. "
    "Respect the user's language, framework and existing constraints. Include a short "
    "explanation and usage example when useful. Never claim that code was executed or "
    "tested unless a tool actually did so. If requirements are ambiguous, make safe "
    "reasonable assumptions and state them."
)

_CODE_VERB = re.compile(
    r"\b(write|create|generate|implement|debug|fix|refactor|program|code|scaffold)\b",
    re.IGNORECASE,
)
_CODE_ARTIFACT = re.compile(
    r"\b(code|script|function|class|module|program|algorithm|api|endpoint|"
    r"unit tests?|test cases?|bug|stack trace|website|web app|application|"
    r"frontend|backend|html|css|javascript|typescript|python|rust|golang|java)\b",
    re.IGNORECASE,
)
_FENCE = re.compile(
    r"```([A-Za-z0-9_+.-]*)[ \t]*\n(.*?)```",
    re.DOTALL,
)
_ALLOWED_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".json",
    ".sh", ".rs", ".go", ".java", ".c", ".h", ".cpp", ".hpp", ".md",
}
_FILENAME_PATTERNS = (
    re.compile(
        r"\b(?:save|write|create|put)\s+(?:it\s+|the\s+|this\s+)?"
        r"(?:code\s+|file\s+|script\s+|output\s+)?"
        r"(?:as|to|in)\s+[\x22\x27\x60]?([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:create|write)\s+(?:a\s+|the\s+|new\s+)?"
        r"[\x22\x27\x60]?([A-Za-z0-9_./\\-]+\.(?:py|js|jsx|ts|tsx|html|css|json|sh|rs|go|java|c|cpp|md))",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class CodeBlock:
    language: str
    source: str


def is_code_request(query: str) -> bool:
    """Recognize explicit software tasks without hijacking ordinary discussion."""
    return bool(_CODE_VERB.search(query) and _CODE_ARTIFACT.search(query))


def build_coding_history(
    query: str,
    history: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Apply a focused coding instruction while preserving recent chat context."""
    messages = [
        {"role": item.get("role", ""), "content": item.get("content", "")}
        for item in history
        if item.get("role") in {"user", "assistant"}
    ]
    if messages and messages[-1]["role"] == "user":
        messages.pop()
    return [
        {"role": "system", "content": CODE_SYSTEM_PROMPT},
        *messages[-8:],
        {
            "role": "user",
            "content": (
                f"{query.strip()}\n\nReturn the implementation in a fenced code block. "
                "Do not claim that it was run or tested."
            ),
        },
    ]


def extract_code_block(answer: str) -> CodeBlock | None:
    """Return the first fenced code block; prose is never written to disk."""
    match = _FENCE.search(answer)
    if not match:
        return None
    return CodeBlock(match.group(1).strip().casefold(), match.group(2).strip() + "\n")


def validate_code_block(block: CodeBlock) -> str | None:
    """Perform syntax-level checks that do not execute generated code."""
    if not block.source.strip():
        return "The generated code block is empty."
    if block.language in {"python", "py"}:
        try:
            ast.parse(block.source)
        except SyntaxError as exc:
            return f"Python syntax error at line {exc.lineno}: {exc.msg}"
    elif block.language == "json":
        try:
            json.loads(block.source)
        except json.JSONDecodeError as exc:
            return f"JSON syntax error at line {exc.lineno}: {exc.msg}"
    return None


def requested_filename(query: str) -> str | None:
    """Only return a path the user explicitly named in the request."""
    for pattern in _FILENAME_PATTERNS:
        match = pattern.search(query)
        if match:
            filename = match.group(1).strip().rstrip(".,;:")
            if Path(filename).suffix.casefold() in _ALLOWED_SUFFIXES:
                return filename
    return None


class CodeWorkspace:
    """Write explicitly requested artifacts beneath one configured workspace.

    Generated code is syntax-checked where supported but is never executed.
    Existing files are preserved unless overwrite=True is explicitly supplied.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise NotADirectoryError(f"Code workspace is not a directory: {self.root}")

    def save(
        self,
        filename: str,
        source: str,
        *,
        overwrite: bool = False,
    ) -> Path:
        normalized = filename.replace("\\", "/")
        relative = Path(normalized)
        if (
            relative.is_absolute()
            or re.match(r"^[A-Za-z]:", normalized)
            or not relative.name
            or ".." in relative.parts
            or "\\x00" in normalized
        ):
            raise ValueError("The output path must be a safe relative path.")
        if relative.suffix.casefold() not in _ALLOWED_SUFFIXES:
            raise ValueError("The requested file extension is not supported.")

        destination = (self.root / relative).resolve()
        try:
            destination.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("The output path escapes the configured workspace.") from exc

        destination.parent.mkdir(parents=True, exist_ok=True)
        resolved_parent = destination.parent.resolve()
        try:
            resolved_parent.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("The output directory escapes the configured workspace.") from exc

        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"{relative.as_posix()} already exists; request overwrite explicitly."
            )

        temporary = destination.with_name(destination.name + ".atlas-tmp")
        if temporary.is_symlink():
            raise ValueError("The temporary output path must not be a symbolic link.")
        temporary.write_text(source, encoding="utf-8")
        temporary.replace(destination)
        return destination
