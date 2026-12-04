import json

from atlas_ai.tokenizer import BPETokenizer, SPECIAL_TO_ID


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

    assert len(tokenizer.encode("zebra")) < len("zebra".encode("utf-8"))
