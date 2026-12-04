"""A corpus-trained byte-level BPE tokenizer."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

SPECIAL_TOKENS = ("<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|eot|>")
SPECIAL_TO_ID = {token: 256 + index for index, token in enumerate(SPECIAL_TOKENS)}
BASE_VOCAB_SIZE = 256 + len(SPECIAL_TOKENS)
_PRETOKENIZER = re.compile(r"\s+|[^\W_]+|_+|[^\w\s]", flags=re.UNICODE)


class BPETokenizer:
    """Byte-level BPE. Every merge is learned from the supplied training text."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = list(merges or [])
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(token) for token in SPECIAL_TOKENS) + ")"
        )
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._token_bytes: list[bytes] = (
            [bytes([index]) for index in range(256)] + [b""] * len(SPECIAL_TOKENS)
        )
        for left, right in self.merges:
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])

    @property
    def vocab_size(self) -> int:
        return BASE_VOCAB_SIZE + len(self.merges)

    @property
    def eot_id(self) -> int:
        return SPECIAL_TO_ID["<|eot|>"]

    @staticmethod
    def _corpus_sample(texts: list[str], max_chars: int) -> list[str]:
        total_chars = sum(len(text) for text in texts)
        if max_chars <= 0 or total_chars <= max_chars:
            return texts

        sampled: list[str] = []
        remaining = max_chars
        for text in texts:
            if remaining <= 0:
                break
            allocation = min(
                len(text),
                max(1, max_chars * len(text) // total_chars),
                remaining,
            )
            if allocation >= len(text):
                piece = text
            else:
                chunk_count = min(3, max(1, allocation // 128))
                chunk_size = max(1, allocation // chunk_count)
                if chunk_count == 1:
                    start = (len(text) - allocation) // 2
                    piece = text[start : start + allocation]
                else:
                    starts = [
                        round(index * (len(text) - chunk_size) / (chunk_count - 1))
                        for index in range(chunk_count)
                    ]
                    piece = "\n".join(
                        text[start : start + chunk_size] for start in starts
                    )[:allocation]
            sampled.append(piece)
            remaining -= len(piece)
        return sampled

    def fit(
        self,
        texts: Iterable[str],
        vocab_size: int = 1024,
        min_frequency: int = 2,
        max_chars: int = 1_000_000,
    ) -> BPETokenizer:
        """Learn BPE merges from a distributed sample of the complete corpus."""
        corpus = self._corpus_sample(list(texts), max_chars)
        vocab: Counter[tuple[int, ...]] = Counter()

        for text in corpus:
            for part in self._special_pattern.split(text):
                if not part or part in SPECIAL_TO_ID:
                    continue
                for piece in _PRETOKENIZER.findall(part):
                    sequence = tuple(piece.encode("utf-8"))
                    if sequence:
                        vocab[sequence] += 1

        merges: list[tuple[int, int]] = []
        for _ in range(max(0, vocab_size - BASE_VOCAB_SIZE)):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence, frequency in vocab.items():
                for pair in zip(sequence, sequence[1:], strict=False):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break
            pair, count = pair_counts.most_common(1)[0]
            if count < min_frequency:
                break

            merged_id = BASE_VOCAB_SIZE + len(merges)
            updated: Counter[tuple[int, ...]] = Counter()
            for sequence, frequency in vocab.items():
                merged: list[int] = []
                index = 0
                while index < len(sequence):
                    if (
                        index + 1 < len(sequence)
                        and (sequence[index], sequence[index + 1]) == pair
                    ):
                        merged.append(merged_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                updated[tuple(merged)] += frequency
            vocab = updated
            merges.append(pair)

        self.__init__(merges)
        return self

    def _encode_piece(self, piece: str) -> list[int]:
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            best_rank: int | None = None
            best_index: int | None = None
            for index, pair in enumerate(zip(ids, ids[1:], strict=False)):
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_index = rank, index
            if best_index is None or best_rank is None:
                break
            ids[best_index : best_index + 2] = [BASE_VOCAB_SIZE + best_rank]
        return ids

    def encode(self, text: str) -> list[int]:
        result: list[int] = []
        for part in self._special_pattern.split(text):
            if not part:
                continue
            special_id = SPECIAL_TO_ID.get(part)
            if special_id is not None:
                result.append(special_id)
            else:
                for piece in _PRETOKENIZER.findall(part):
                    result.extend(self._encode_piece(piece))
        return result

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        special_by_id = {value: key for key, value in SPECIAL_TO_ID.items()}
        for token_id in ids:
            token_id = int(token_id)
            if token_id in special_by_id:
                if not skip_special_tokens:
                    raw.extend(special_by_id[token_id].encode("utf-8"))
                continue
            if token_id < 0 or token_id >= len(self._token_bytes):
                continue
            raw.extend(self._token_bytes[token_id])
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, object]:
        return {"version": 1, "merges": [list(pair) for pair in self.merges]}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> BPETokenizer:
        if payload.get("version") != 1:
            raise ValueError("Unsupported tokenizer format version.")
        raw_merges = payload.get("merges", [])
        if not isinstance(raw_merges, list):
            raise ValueError("Tokenizer merges must be a list.")
        merges = [(int(pair[0]), int(pair[1])) for pair in raw_merges]
        for index, (left, right) in enumerate(merges):
            if left < 0 or right < 0:
                raise ValueError("Tokenizer merge IDs cannot be negative.")
            if left >= BASE_VOCAB_SIZE + index or right >= BASE_VOCAB_SIZE + index:
                raise ValueError("Tokenizer merge references a token that does not exist yet.")
        return cls(merges)
