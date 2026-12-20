"""Offline, zero-dependency text-to-speech output for Atlas.

Supports native OS speech synthesizers without network calls or API keys:
- Windows: System.Speech.Synthesis.SpeechSynthesizer via PowerShell
- macOS: ``say``
- Linux: ``espeak-ng``, ``espeak`` or ``spd-say``
- Optional fallback: ``pyttsx3`` if installed
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Callable

SUPPORTED_BACKENDS = ("auto", "sapi", "say", "espeak-ng", "espeak", "spd-say", "pyttsx3")

_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]+)`")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+")
_SOURCE_SECTION = re.compile(r"\n+Sources:\n(?:\[S\d+\].*(?:\n|$))+", re.IGNORECASE)
_CITATION_TAG = re.compile(r"\s*\[S\d+\]")
_MD_HEADER = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_MD_EMPHASIS = re.compile(r"(\*\*|__|\*|_)")
_MULTI_SPACE = re.compile(r"\s+")


def text_for_speech(text: str) -> str:
    """Convert a chat/agent response into natural plain text suitable for TTS."""
    if not text or not text.strip():
        return ""
    cleaned = _SOURCE_SECTION.sub("", text)
    cleaned = _CODE_FENCE.sub(" (code block omitted). ", cleaned)
    cleaned = _MD_LINK.sub(r"\1", cleaned)
    cleaned = _URL.sub("link", cleaned)
    cleaned = _INLINE_CODE.sub(r"\1", cleaned)
    cleaned = _CITATION_TAG.sub("", cleaned)
    cleaned = _MD_HEADER.sub("", cleaned)
    cleaned = _MD_BULLET.sub("", cleaned)
    cleaned = _MD_EMPHASIS.sub("", cleaned)
    cleaned = _MULTI_SPACE.sub(" ", cleaned).strip()
    return cleaned


def _backend_available(name: str, platform: str) -> bool:
    if name == "sapi":
        return platform.startswith("win") and bool(
            shutil.which("powershell") or shutil.which("pwsh")
        )
    if name == "say":
        return platform == "darwin" and bool(shutil.which("say"))
    if name in {"espeak-ng", "espeak", "spd-say"}:
        return bool(shutil.which(name))
    if name == "pyttsx3":
        return importlib.util.find_spec("pyttsx3") is not None
    return False


def detect_backend(preferred: str = "auto", platform: str | None = None) -> str | None:
    """Select an available offline TTS backend for the current platform."""
    if preferred not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported TTS backend {preferred!r}; "
            f"expected one of {SUPPORTED_BACKENDS}."
        )
    current_platform = platform or sys.platform
    if preferred != "auto":
        return preferred if _backend_available(preferred, current_platform) else None

    candidates: tuple[str, ...]
    if current_platform.startswith("win"):
        candidates = ("sapi", "espeak-ng", "espeak", "pyttsx3")
    elif current_platform == "darwin":
        candidates = ("say", "espeak-ng", "espeak", "pyttsx3")
    else:
        candidates = ("espeak-ng", "espeak", "spd-say", "pyttsx3")

    for candidate in candidates:
        if _backend_available(candidate, current_platform):
            return candidate
    return None


def _default_run(
    command: list[str],
    input_text: str,
    timeout: float,
) -> int:
    completed = subprocess.run(
        command,
        input=input_text,
        text=True,
        encoding="utf-8",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    return completed.returncode


class SpeechEngine:
    """Speak Atlas responses aloud using a local OS synthesizer."""

    def __init__(
        self,
        backend: str = "auto",
        rate: int = 0,
        timeout: float = 60.0,
        run_fn: Callable[[list[str], str, float], int] | None = None,
    ) -> None:
        self.requested_backend = backend
        self.backend = detect_backend(backend)
        self.rate = max(-10, min(10, int(rate)))
        self.timeout = float(timeout)
        self._run_fn = run_fn or _default_run
        self._pyttsx3_engine: object | None = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def describe(self) -> str:
        if not self.backend:
            return "unavailable (install espeak-ng or pyttsx3, or use Windows/macOS)"
        return f"{self.backend} (rate={self.rate:+d})"

    def _build_command(self, spoken: str) -> tuple[list[str], str] | None:
        if self.backend == "sapi":
            shell = shutil.which("powershell") or shutil.which("pwsh")
            if not shell:
                return None
            # Text is read strictly from stdin to prevent command injection.
            script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {self.rate}; "
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
                "$t = [Console]::In.ReadToEnd(); "
                "if ($t.Trim()) { $s.Speak($t) }"
            )
            return ([shell, "-NoProfile", "-NonInteractive", "-Command", script], spoken)

        if self.backend == "say":
            wpm = max(90, min(360, 175 + self.rate * 15))
            return (["say", "-r", str(wpm)], spoken)

        if self.backend in {"espeak-ng", "espeak"}:
            wpm = max(80, min(360, 165 + self.rate * 15))
            return ([self.backend, "-s", str(wpm), "--stdin"], spoken)

        if self.backend == "spd-say":
            pct = max(-100, min(100, self.rate * 10))
            return (["spd-say", "-r", str(pct), "-e"], spoken)

        return None

    def speak(self, text: str) -> bool:
        """Speak text aloud. Returns True when audio playback was dispatched."""
        spoken = text_for_speech(text)
        if not spoken or self.backend is None:
            return False

        if self.backend == "pyttsx3":
            try:
                import pyttsx3  # type: ignore[import-not-found]

                if self._pyttsx3_engine is None:
                    self._pyttsx3_engine = pyttsx3.init()
                engine = self._pyttsx3_engine
                engine.setProperty("rate", max(80, min(360, 175 + self.rate * 15)))  # type: ignore[attr-defined]
                engine.say(spoken)  # type: ignore[attr-defined]
                engine.runAndWait()  # type: ignore[attr-defined]
            except Exception:
                return False
            return True

        spec = self._build_command(spoken)
        if spec is None:
            return False
        command, stdin_text = spec
        try:
            returncode = self._run_fn(command, stdin_text, self.timeout)
        except (OSError, subprocess.SubprocessError):
            return False
        return returncode == 0
