import json

from atlas_ai.tokenizer import SPECIAL_TO_ID, BPETokenizer


def test_byte_bpe_round_trip_unicode_and_punctuation() -> None:
    samples = ["Hello, Atlas!", "नमस्ते दुनिया", "café — 東京", "line one\nline two"]
    tokenizer = BPETokenizer().fit(samples, vocab_size=320, min_frequency=1)

    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_special_tokens_are_atomic() -> None:
    tokenizer = BPETokenizer().fit(["hello user assistant"], vocab_size=280, min_frequency=1)
    ids = tokenizer.encode("hello<|user|>world")

    assert SPECIAL_TO_ID["<|user|>"] in ids
    assert tokenizer.decode(ids) == "helloworld"


def test_tokenizer_serialization_preserves_encoding() -> None:
    tokenizer = BPETokenizer().fit(
        ["hello hello atlas", "hello there"],
        vocab_size=300,
        min_frequency=1,
    )
    restored = BPETokenizer.from_dict(json.loads(json.dumps(tokenizer.to_dict())))

    assert restored.encode("hello atlas") == tokenizer.encode("hello atlas")
    assert restored.decode(restored.encode("hello atlas")) == "hello atlas"


def test_bpe_sampling_includes_late_documents() -> None:
    corpus = [
        "alpha " * 100,
        "bravo " * 100,
        "charlie " * 100,
        "zebra " * 100,
    ]
    tokenizer = BPETokenizer().fit(
        corpus,
        vocab_size=320,
        min_frequency=2,
        max_chars=160,
    )

    assert len(tokenizer.encode("zebra")) < len(b"zebra")


def test_v2_pretokenizer_compresses_spaces_and_round_trips_edge_cases() -> None:
    samples = [
        "I'm testing don't won't it's Atlas!",
        "12345 foo_bar  baz\n\tqux",
        "नमस्ते दुनिया 🙂 café — 東京",
    ]
    v2 = BPETokenizer(pretokenizer="v2").fit(samples, vocab_size=360, min_frequency=1)
    for sample in samples:
        assert v2.decode(v2.encode(sample)) == sample

    prose = "the quick brown fox jumps over the lazy dog and runs away " * 5
    v1_fit = BPETokenizer(pretokenizer="v1").fit([prose], vocab_size=300, min_frequency=2)
    v2_fit = BPETokenizer(pretokenizer="v2").fit([prose], vocab_size=300, min_frequency=2)
    assert len(v2_fit.encode(prose)) < len(v1_fit.encode(prose))


def test_legacy_tokenizer_dict_without_pretokenizer_defaults_to_v1() -> None:
    legacy = BPETokenizer.from_dict({"version": 1, "merges": []})
    assert legacy.pretokenizer == "v1"
    assert legacy.decode(legacy.encode("hello world")) == "hello world"

