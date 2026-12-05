import json

import torch

from atlas_ai.chat import load_checkpoint, reply
from atlas_ai.data import serialize_conversation
from atlas_ai.tokenizer import BPETokenizer, SPECIAL_TO_ID
from atlas_ai.train import assistant_target_mask, build_parser, split_texts, train


def _write_tiny_corpus(path) -> None:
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
    path.write_text(
        "\n".join(json.dumps(item) for item in examples * 8),
        encoding="utf-8",
    )


def _tiny_args(data_path, checkpoint_dir, steps: int, extra: list[str] | None = None):
    return build_parser().parse_args(
        [
            "--data", str(data_path),
            "--output", str(checkpoint_dir),
            "--steps", str(steps),
            "--vocab-size", "280",
            "--block-size", "16",
            "--batch-size", "2",
            "--n-embd", "16",
            "--n-layer", "1",
            "--n-head", "2",
            "--dropout", "0",
            "--min-frequency", "1",
            "--tokenizer-max-chars", "10000",
            "--eval-every", "1",
            "--eval-steps", "2",
            "--save-every", "1",
            "--device", "cpu",
            *(extra or []),
        ]
    )


def test_assistant_target_mask_excludes_prompts_and_role_markers() -> None:
    text = serialize_conversation(
        [
            {"role": "user", "content": "What is two plus two?"},
            {"role": "assistant", "content": "Two plus two is four."},
        ]
    )
    tokenizer = BPETokenizer()
    token_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    mask = assistant_target_mask(token_ids)
    values = token_ids.tolist()
    assistant_index = values.index(SPECIAL_TO_ID["<|assistant|>"])
    eot_index = values.index(SPECIAL_TO_ID["<|eot|>"])

    assert not mask[: assistant_index + 1].any()
    assert mask[assistant_index + 1 : eot_index].all()
    assert not mask[eot_index]


def test_split_texts_is_deterministic_and_disjoint() -> None:
    texts = [f"conversation {index}" for index in range(20)]
    train_a, val_a = split_texts(texts, 0.2, 42)
    train_b, val_b = split_texts(texts, 0.2, 42)

    assert train_a == train_b
    assert val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert len(val_a) == 4


def test_tiny_training_run_saves_loadable_checkpoint(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    checkpoint_dir = tmp_path / "checkpoint"

    train(_tiny_args(data_path, checkpoint_dir, 2))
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
    payload = __import__("torch").load(
        checkpoint_dir / "atlas.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert payload["loss_mode"] == "assistant_only_v1"
    assert model.config.vocab_size == tokenizer.vocab_size
    assert isinstance(answer, str)
    assert (checkpoint_dir / "atlas.pt").is_file()
    assert (checkpoint_dir / "tokenizer.json").is_file()
    assert (checkpoint_dir / "training_metrics.jsonl").is_file()
    assert (checkpoint_dir / "best" / "atlas.pt").is_file()


def test_training_resumes_optimizer_and_step_from_checkpoint(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    checkpoint_dir = tmp_path / "checkpoint"

    train(_tiny_args(data_path, checkpoint_dir, 2))
    train(
        _tiny_args(
            data_path,
            checkpoint_dir,
            3,
            ["--resume-from", str(checkpoint_dir)],
        )
    )
    _, _, _, step = load_checkpoint(checkpoint_dir, "cpu")

    assert step == 3


def test_resume_rejects_a_different_dataset(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    checkpoint_dir = tmp_path / "checkpoint"
    train(_tiny_args(data_path, checkpoint_dir, 2))

    with data_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
        handle.write(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "new"},
                        {"role": "assistant", "content": "new answer"},
                    ]
                }
            )
            + "\n"
        )

    try:
        train(
            _tiny_args(
                data_path,
                checkpoint_dir,
                3,
                ["--resume-from", str(checkpoint_dir)],
            )
        )
    except ValueError as error:
        assert "different data" in str(error)
    else:
        raise AssertionError("Resume should reject a changed dataset.")
