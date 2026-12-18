"""Local BM25 knowledge retrieval with transparent source citations."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_WORDS = re.compile(r"[a-z0-9]+")
_SUPPORTED_SUFFIXES = {".md", ".txt", ".rst"}
_STOP_WORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "for", "from",
    "had", "has", "have", "he", "her", "here", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "may", "might", "more", "most", "no", "not",
    "of", "on", "or", "our", "out", "over", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "up", "us",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "why", "will", "with", "would", "you", "your",
}


def _terms(text: str) -> list[str]:
    return [
        word for word in _WORDS.findall(text.casefold())
        if word not in _STOP_WORDS
    ]


@dataclass(frozen=True)
class KnowledgeChunk:
    source: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class KnowledgeHit:
    source: str
    start_line: int
    end_line: int
    text: str
    score: float
    coverage: float = 1.0


class KnowledgeBase:
    """A dependency-free BM25 index over user-provided text documents."""

    def __init__(self, chunks: list[KnowledgeChunk]) -> None:
        if not chunks:
            raise ValueError("The knowledge base contains no indexed text.")
        self.chunks = chunks
        self._postings = [Counter(_terms(chunk.text)) for chunk in chunks]
        self._lengths = [sum(counts.values()) for counts in self._postings]
        self._average_length = sum(self._lengths) / max(len(self._lengths), 1)
        document_frequency: Counter[str] = Counter()
        for counts in self._postings:
            document_frequency.update(counts.keys())
        self._document_frequency = document_frequency

    @staticmethod
    def _split_text(
        text: str,
        source: str,
        max_chars: int,
    ) -> list[KnowledgeChunk]:
        lines = text.splitlines()
        chunks: list[KnowledgeChunk] = []
        pending: list[str] = []
        pending_size = 0
        start_line = 1

        def flush(end_line: int) -> None:
            nonlocal pending, pending_size, start_line
            if pending:
                content = "\n".join(pending).strip()
                if content:
                    chunks.append(
                        KnowledgeChunk(source, start_line, end_line, content)
                    )
            pending = []
            pending_size = 0

        for line_number, line in enumerate(lines, 1):
            if len(line) > max_chars:
                flush(line_number - 1)
                for offset in range(0, len(line), max_chars):
                    piece = line[offset : offset + max_chars].strip()
                    if piece:
                        chunks.append(
                            KnowledgeChunk(source, line_number, line_number, piece)
                        )
                start_line = line_number + 1
                continue

            extra = len(line) + (1 if pending else 0)
            if pending and pending_size + extra > max_chars:
                flush(line_number - 1)
                start_line = line_number
            elif not pending:
                start_line = line_number
            pending.append(line)
            pending_size += extra

        flush(len(lines))
        return chunks

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        max_chars: int = 1200,
        max_file_bytes: int = 5_000_000,
    ) -> KnowledgeBase:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Knowledge directory not found: {root}")
        if max_chars < 200:
            raise ValueError("max_chars must be at least 200.")

        chunks: list[KnowledgeChunk] = []
        for path in sorted(root.rglob("*")):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.casefold() not in _SUPPORTED_SUFFIXES
            ):
                continue
            try:
                resolved_path = path.resolve(strict=True)
                resolved_path.relative_to(root)
            except (OSError, RuntimeError, ValueError):
                continue
            if path.stat().st_size > max_file_bytes:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            relative = path.relative_to(root).as_posix()
            chunks.extend(cls._split_text(text, relative, max_chars))

        if not chunks:
            raise ValueError(
                f"No readable Markdown, text or RST files found in {root}."
            )
        return cls(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_coverage: float = 0.25,
    ) -> list[KnowledgeHit]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("min_coverage must be between 0 and 1.")
        query_terms = set(_terms(query))
        if not query_terms:
            return []

        document_count = len(self.chunks)
        ranked: list[KnowledgeHit] = []
        k1 = 1.5
        b = 0.75
        for index, counts in enumerate(self._postings):
            length = self._lengths[index]
            score = 0.0
            matched_terms = 0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                matched_terms += 1
                df = self._document_frequency[term]
                inverse_frequency = math.log(
                    1.0 + (document_count - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + k1 * (
                    1.0 - b + b * length / max(self._average_length, 1.0)
                )
                score += (
                    inverse_frequency * frequency * (k1 + 1.0) / denominator
                )
            coverage = matched_terms / len(query_terms)
            if coverage < min_coverage or score <= 0:
                continue
            chunk = self.chunks[index]
            if query.strip() and query.casefold() in chunk.text.casefold():
                score *= 1.2
            ranked.append(
                KnowledgeHit(
                    chunk.source,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.text,
                    score,
                    coverage,
                )
            )
        ranked.sort(key=lambda hit: hit.score, reverse=True)
        return ranked[:top_k]

    def save(self, path: str | Path) -> Path:
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeBase:
        source = Path(path).expanduser()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("Unsupported Atlas knowledge index format.")
        raw_chunks = payload.get("chunks")
        if not isinstance(raw_chunks, list):
            raise ValueError("Knowledge index chunks must be a list.")
        chunks: list[KnowledgeChunk] = []
        for item in raw_chunks:
            if not isinstance(item, dict):
                raise ValueError("Invalid knowledge chunk.")
            source_name = item.get("source")
            text = item.get("text")
            start_line = item.get("start_line")
            end_line = item.get("end_line")
            if (
                not isinstance(source_name, str)
                or not isinstance(text, str)
                or not isinstance(start_line, int)
                or not isinstance(end_line, int)
                or start_line < 1
                or end_line < start_line
            ):
                raise ValueError("Invalid knowledge chunk fields.")
            chunks.append(KnowledgeChunk(source_name, start_line, end_line, text))
        return cls(chunks)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build an offline Atlas knowledge index from local documents."
    )
    parser.add_argument(
        "directory",
        help="folder containing Markdown, TXT or RST files",
    )
    parser.add_argument("--output", default="atlas-knowledge.json")
    parser.add_argument("--max-chars", type=int, default=1200)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    knowledge = KnowledgeBase.from_directory(
        args.directory,
        max_chars=args.max_chars,
    )
    output = knowledge.save(args.output)
    print(
        f"Indexed {len(knowledge.chunks):,} text chunks from "
        f"{args.directory} into {output}."
    )


if __name__ == "__main__":
    main()
