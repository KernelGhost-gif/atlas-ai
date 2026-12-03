import json

from atlas_ai.chat import load_checkpoint, reply
from atlas_ai.train import build_parser, train


def test_tiny_training_run_saves_loadable_checkpoint(tmp_path) -> None:
    examples = [
        {
            "messages": [
                {"role": "user", "content": "Hello Atlas"},
                {"role": "assistant", "content": "Hello. I am Atlas."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is two plus two?"},
                {"role": "assistant", "content": "Two plus two is four."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Tell me about the moon."},
                {"role": "assistant", "content": "The Moon orbits Earth."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Why do plants need light?"},
                {"role": "assistant", "content": "Plants use light for photosynthesis."},
            ]
        },
    ]
    data_path = tmp_path / "tiny.jsonl"
    data_path.write_text(
        "\n".join(json.dumps(item) for item in examples * 8),
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "checkpoint"
    args = build_parser().parse_args(
        [
            "--data", str(data_path),
            "--output", str(checkpoint_dir),
            "--steps", "2",
            "--vocab-size", "280",
            "--block-size", "16",
            "--batch-size", "2",
            "--n-embd", "16",
            "--n-layer", "1",
            "--n-head", "2",
            "--dropout", "0",
            "--min-frequency", "1",
            "--tokenizer-max-chars", "10000",
            "--log-every", "1",
            "--device", "cpu",
        ]
    )

    train(args)
    model, tokenizer, device, step = load_checkpoint(checkpoint_dir, "cpu")
    answer = reply(
        model,
        tokenizer,
        device,
        [{"role": "user", "content": "Hello Atlas"}],
        max_new_tokens=3,
        temperature=0,
        top_k=0,
    )

    assert step == 2
    assert model.config.vocab_size == tokenizer.vocab_size
    assert isinstance(answer, str)
    assert (checkpoint_dir / "atlas.pt").is_file()
    assert (checkpoint_dir / "tokenizer.json").is_file()
