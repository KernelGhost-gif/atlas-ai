"""A corpus-trained byte-level BPE tokenizer with incremental merge training."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

SPECIAL_TOKENS = ("<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|eot|>")
SPECIAL_TO_ID = {token: 256 + index for index, token in enumerate(SPECIAL_TOKENS)}
BASE_VOCAB_SIZE = 256 + len(SPECIAL_TOKENS)

# Legacy pretokenizer preserved for loading v1 checkpoints identically.
_PRETOKENIZER_V1 = re.compile(r"\s+|[^\W_]+|_+|[^\w\s]", flags=re.UNICODE)

# Space-attaching pretokenizer (GPT-style) that folds a leading space into words,
# cutting token counts by ~30-40% on English prose while remaining pure stdlib.
_PRETOKENIZER_V2 = re.compile(
    r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])"
    r"| ?[^\W\d_]+"
    r"| ?[0-9]{1,3}"
    r"| ?_+"
    r"| ?[^\s\w]+"
    r"|\s+",
    flags=re.UNICODE,
)

SUPPORTED_PRETOKENIZERS = {
    "v1": _PRETOKENIZER_V1,
    "v2": _PRETOKENIZER_V2,
}


class BPETokenizer:
    """Byte-level BPE. Every merge is learned from the supplied training text."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        pretokenizer: str = "v2",
    ) -> None:
        if pretokenizer not in SUPPORTED_PRETOKENIZERS:
            raise ValueError(
                f"Unsupported pretokenizer {pretokenizer!r}; "
                f"expected one of {tuple(SUPPORTED_PRETOKENIZERS)}."
            )
        self.merges = list(merges or [])
        self.pretokenizer = pretokenizer
        self._pretokenizer = SUPPORTED_PRETOKENIZERS[pretokenizer]
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(token) for token in SPECIAL_TOKENS) + ")"
        )
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._token_bytes: list[bytes] = (
            [bytes([index]) for index in range(256)] + [b""] * len(SPECIAL_TOKENS)
        )
        for left, right in self.merges:
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._encode_cache: dict[str, list[int]] = {}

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
        vocab_size: int = 2048,
        min_frequency: int = 2,
        max_chars: int = 1_000_000,
    ) -> BPETokenizer:
        """Learn BPE merges incrementally from a distributed sample of the corpus."""
        corpus = self._corpus_sample(list(texts), max_chars)
        vocab: Counter[tuple[int, ...]] = Counter()

        for text in corpus:
            for part in self._special_pattern.split(text):
                if not part or part in SPECIAL_TO_ID:
                    continue
                for piece in self._pretokenizer.findall(part):
                    sequence = tuple(piece.encode("utf-8"))
                    if sequence:
                        vocab[sequence] += 1

        words: list[list[int]] = []
        freqs: list[int] = []
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for word_idx, (sequence, frequency) in enumerate(vocab.items()):
            seq_list = list(sequence)
            words.append(seq_list)
            freqs.append(frequency)
            if len(seq_list) < 2:
                continue
            for pair in zip(seq_list, seq_list[1:], strict=False):
                pair_counts[pair] += frequency
                pair_to_words[pair].add(word_idx)

        merges: list[tuple[int, int]] = []
        target_merges = max(0, vocab_size - BASE_VOCAB_SIZE)

        for _ in range(target_merges):
            best_pair: tuple[int, int] | None = None
            best_count = min_frequency - 1
            for pair, count in pair_counts.items():
                if count > best_count or (
                    count == best_count and best_pair is not None and pair < best_pair
                ):
                    best_count = count
                    best_pair = pair
            if best_pair is None or best_count < min_frequency:
                break

            merged_id = BASE_VOCAB_SIZE + len(merges)
            merges.append(best_pair)
            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for word_idx in affected:
                seq = words[word_idx]
                freq = freqs[word_idx]
                if len(seq) < 2:
                    continue

                # Remove old pair contributions for this word.
                old_pairs: Counter[tuple[int, int]] = Counter(
                    zip(seq, seq[1:], strict=False)
                )
                for old_pair, occurrences in old_pairs.items():
                    if old_pair == best_pair:
                        continue
                    new_count = pair_counts.get(old_pair, 0) - occurrences * freq
                    if new_count <= 0:
                        pair_counts.pop(old_pair, None)
                    else:
                        pair_counts[old_pair] = new_count
                    pair_to_words[old_pair].discard(word_idx)
                    if not pair_to_words[old_pair]:
                        pair_to_words.pop(old_pair, None)

                # Apply merge to this word.
                merged: list[int] = []
                index = 0
                length = len(seq)
                while index < length:
                    if (
                        index + 1 < length
                        and seq[index] == best_pair[0]
                        and seq[index + 1] == best_pair[1]
                    ):
                        merged.append(merged_id)
                        index += 2
                    else:
                        merged.append(seq[index])
                        index += 1
                words[word_idx] = merged

                # Add new pair contributions for this word.
                if len(merged) >= 2:
                    for new_pair in zip(merged, merged[1:], strict=False):
                        pair_counts[new_pair] += freq
                        pair_to_words[new_pair].add(word_idx)

        self.__init__(merges, pretokenizer=self.pretokenizer)
        return self

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self._encode_cache.get(piece)
        if cached is not None:
            return cached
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
        if len(self._encode_cache) < 65_536:
            self._encode_cache[piece] = ids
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
                for piece in self._pretokenizer.findall(part):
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
        return {
            "version": 1,
            "pretokenizer": self.pretokenizer,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> BPETokenizer:
        if payload.get("version") != 1:
            raise ValueError("Unsupported tokenizer format version.")
        pretokenizer = str(payload.get("pretokenizer", "v1"))
        if pretokenizer not in SUPPORTED_PRETOKENIZERS:
            raise ValueError(f"Unsupported tokenizer pretokenizer: {pretokenizer!r}.")
        raw_merges = payload.get("merges", [])
        if not isinstance(raw_merges, list):
            raise ValueError("Tokenizer merges must be a list.")
        merges = [(int(pair[0]), int(pair[1])) for pair in raw_merges]
        for index, (left, right) in enumerate(merges):
            if left < 0 or right < 0:
                raise ValueError("Tokenizer merge IDs cannot be negative.")
            if left >= BASE_VOCAB_SIZE + index or right >= BASE_VOCAB_SIZE + index:
                raise ValueError("Tokenizer merge references a token that does not exist yet.")
        return cls(merges, pretokenizer=pretokenizer)
