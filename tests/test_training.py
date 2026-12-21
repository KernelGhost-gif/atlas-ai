import json

import torch

from atlas_ai.chat import load_checkpoint, reply
from atlas_ai.data import load_training_texts, serialize_conversation
from atlas_ai.tokenizer import SPECIAL_TO_ID, BPETokenizer
from atlas_ai.train import (
    _assistant_window_offsets,
    assistant_target_mask,
    build_parser,
    encode_training_corpus,
    fingerprint_validation_sample,
    select_validation_windows,
    split_texts,
    train,
)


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
    assert mask[eot_index]




def test_training_windows_anchor_on_assistant_replies_and_stay_in_conversation() -> None:
    texts = [
        serialize_conversation(
            [
                {"role": "user", "content": "What is two plus two?"},
                {
                    "role": "assistant",
                    "content": "Two plus two is four. " * 30,
                },
            ]
        ),
        serialize_conversation(
            [
                {"role": "user", "content": "Name a planet."},
                {"role": "assistant", "content": "Mars."},
            ]
        ),
    ]
    tokenizer = BPETokenizer().fit(texts, vocab_size=320, min_frequency=1)
    tokens, mask, starts = encode_training_corpus(texts, tokenizer, block_size=32)

    assert starts.numel() >= 3
    for raw_start in starts.tolist():
        start = int(raw_start)
        target_mask = mask[start + 1 : start + 33]
        assert target_mask.any()
        assert start + 33 <= len(tokens)

    first_text_tokens = len(tokenizer.encode(texts[0]))
    second_text_tokens = len(tokenizer.encode(texts[1]))
    first_window = tokens[int(starts[0]) : int(starts[0]) + 32]
    assert SPECIAL_TO_ID["<|user|>"] in first_window.tolist()
    assert SPECIAL_TO_ID["<|assistant|>"] in first_window.tolist()
    first_starts = [start for start in starts.tolist() if start < first_text_tokens]
    second_starts = [start for start in starts.tolist() if start >= first_text_tokens]

    assert first_starts
    assert second_starts
    assert all(start + 33 <= first_text_tokens for start in first_starts)
    assert all(
        start + 33 <= first_text_tokens + second_text_tokens
        for start in second_starts
    )


def test_response_window_offsets_cover_long_answers_without_mid_answer_start_only() -> None:
    text = serialize_conversation(
        [
            {"role": "user", "content": "Explain photosynthesis."},
            {"role": "assistant", "content": "Plants use light. " * 80},
        ]
    )
    tokenizer = BPETokenizer().fit([text], vocab_size=320, min_frequency=1)
    token_ids = tokenizer.encode(text)
    mask = assistant_target_mask(torch.tensor(token_ids, dtype=torch.long))

    starts = _assistant_window_offsets(token_ids, mask, block_size=32)

    assert len(starts) >= 3
    assert starts == sorted(set(starts))
    assert all(start + 33 <= len(token_ids) for start in starts)

    # Every assistant response token, including the end-of-turn marker, must
    # appear in at least one supervised target window.
    covered = torch.zeros_like(mask)
    for start in starts:
        covered[start + 1 : start + 33] |= mask[start + 1 : start + 33]
    assert torch.all(covered[mask])




def test_validation_window_selection_is_stable_and_does_not_consume_training_rng() -> None:
    valid_starts = torch.arange(0, 300, 3, dtype=torch.long)
    torch.manual_seed(1234)
    rng_before = torch.get_rng_state().clone()

    selected = select_validation_windows(
        valid_starts,
        batch_size=4,
        eval_steps=5,
        seed=77,
    )

    assert torch.equal(torch.get_rng_state(), rng_before)
    assert selected.numel() == 20
    assert selected.tolist() == sorted(set(selected.tolist()))
    assert set(selected.tolist()).issubset(set(valid_starts.tolist()))

    torch.manual_seed(9876)
    second_rng_before = torch.get_rng_state().clone()
    repeated = select_validation_windows(
        valid_starts,
        batch_size=4,
        eval_steps=5,
        seed=77,
    )
    assert torch.equal(torch.get_rng_state(), second_rng_before)
    assert torch.equal(selected, repeated)




def test_validation_fingerprint_changes_with_validation_split_and_sample_settings(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    args = _tiny_args(data_path, tmp_path / "checkpoint", 2)
    texts = ["validation example one", "validation example two"]
    starts = torch.tensor([3, 9, 15, 21], dtype=torch.long)

    original = fingerprint_validation_sample(texts, starts, args)
    repeated = fingerprint_validation_sample(texts, starts.clone(), args)
    assert original == repeated

    args.seed += 1
    assert fingerprint_validation_sample(texts, starts, args) != original
    args.seed -= 1

    args.eval_steps += 1
    assert fingerprint_validation_sample(texts, starts, args) != original
    args.eval_steps -= 1

    assert (
        fingerprint_validation_sample(texts + ["new held-out text"], starts, args)
        != original
    )

def test_validation_window_selection_uses_all_available_windows() -> None:
    valid_starts = torch.tensor([9, 3, 15], dtype=torch.long)

    selected = select_validation_windows(
        valid_starts,
        batch_size=8,
        eval_steps=10,
        seed=42,
    )

    assert selected.tolist() == [3, 9, 15]


def test_validation_window_selection_rejects_invalid_inputs() -> None:
    try:
        select_validation_windows(torch.empty(0, dtype=torch.long), 2, 2, 1)
    except ValueError as error:
        assert "valid_starts" in str(error)
    else:
        raise AssertionError("Empty validation starts must be rejected.")

    try:
        select_validation_windows(torch.tensor([1]), 0, 2, 1)
    except ValueError as error:
        assert "batch_size" in str(error)
    else:
        raise AssertionError("A non-positive batch size must be rejected.")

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
    payload = torch.load(
        checkpoint_dir / "atlas.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert payload["loss_mode"] == "assistant_context_windows_v3"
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


def test_legacy_checkpoint_can_resume_into_response_aligned_training(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    original_dir = tmp_path / "original"
    seed_dir = tmp_path / "seed"
    resumed_dir = tmp_path / "resumed"

    train(_tiny_args(data_path, original_dir, 2))
    seed_dir.mkdir()
    payload = torch.load(
        original_dir / "atlas.pt",
        map_location="cpu",
        weights_only=False,
    )
    payload["loss_mode"] = "assistant_only_v1"
    torch.save(payload, seed_dir / "atlas.pt")

    train(
        _tiny_args(
            data_path,
            resumed_dir,
            3,
            ["--resume-from", str(seed_dir)],
        )
    )

    checkpoint = torch.load(
        resumed_dir / "atlas.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["step"] == 3
    assert checkpoint["loss_mode"] == "assistant_context_windows_v3"
    assert (resumed_dir / "best" / "atlas.pt").is_file()




def test_v2_checkpoint_resumes_with_new_gap_free_objective(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    checkpoint_dir = tmp_path / "checkpoint"

    train(_tiny_args(data_path, checkpoint_dir, 2))
    checkpoint_path = checkpoint_dir / "atlas.pt"
    best_checkpoint_path = checkpoint_dir / "best" / "atlas.pt"

    for path in (checkpoint_path, best_checkpoint_path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        payload["loss_mode"] = "assistant_context_windows_v2"
        payload["best_val_loss"] = 0.0
        torch.save(payload, path)

    metrics_path = checkpoint_dir / "training_metrics.jsonl"
    old_metrics = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for item in old_metrics:
        item["loss_mode"] = "assistant_context_windows_v2"
    metrics_path.write_text(
        "".join(json.dumps(item) + "\n" for item in old_metrics),
        encoding="utf-8",
    )

    train(
        _tiny_args(
            data_path,
            checkpoint_dir,
            3,
            ["--resume-from", str(checkpoint_dir)],
        )
    )

    resumed = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    best = torch.load(
        best_checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    new_metrics = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    archived_path = (
        checkpoint_dir / "training_metrics_assistant_context_windows_v2.jsonl"
    )
    archived_metrics = [
        json.loads(line)
        for line in archived_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert resumed["loss_mode"] == "assistant_context_windows_v3"
    assert best["loss_mode"] == "assistant_context_windows_v3"
    assert resumed["best_val_loss"] > 0.0
    assert new_metrics
    assert all(
        item["loss_mode"] == "assistant_context_windows_v3"
        for item in new_metrics
    )
    assert archived_metrics
    assert all(
        item["loss_mode"] == "assistant_context_windows_v2"
        for item in archived_metrics
    )




def test_resume_resets_best_loss_when_validation_policy_changes(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    checkpoint_dir = tmp_path / "checkpoint"

    train(_tiny_args(data_path, checkpoint_dir, 2))
    checkpoint_path = checkpoint_dir / "atlas.pt"
    best_checkpoint_path = checkpoint_dir / "best" / "atlas.pt"

    old_validation_fingerprint = "previous-sample-fingerprint"
    for path in (checkpoint_path, best_checkpoint_path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        payload["validation_mode"] = "fixed_validation_windows_v1"
        payload["validation_fingerprint"] = old_validation_fingerprint
        payload["best_val_loss"] = 0.0
        torch.save(payload, path)

    metrics_path = checkpoint_dir / "training_metrics.jsonl"
    previous_metrics = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for item in previous_metrics:
        item["validation_mode"] = "fixed_validation_windows_v1"
        item["validation_fingerprint"] = old_validation_fingerprint
    metrics_path.write_text(
        "".join(json.dumps(item) + "\n" for item in previous_metrics),
        encoding="utf-8",
    )

    train(
        _tiny_args(
            data_path,
            checkpoint_dir,
            3,
            ["--resume-from", str(checkpoint_dir)],
        )
    )

    resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    best = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
    current_metrics = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    archived_path = (
        checkpoint_dir
        / (
            "training_metrics_fixed_validation_windows_v1_"
            f"{old_validation_fingerprint[:12]}.jsonl"
        )
    )
    archived_metrics = [
        json.loads(line)
        for line in archived_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert resumed["validation_mode"] == "fixed_validation_windows_v1"
    assert best["validation_mode"] == "fixed_validation_windows_v1"
    assert resumed["validation_fingerprint"] != old_validation_fingerprint
    assert best["validation_fingerprint"] == resumed["validation_fingerprint"]
    assert resumed["best_val_loss"] > 0.0
    assert current_metrics
    assert all(
        item["validation_mode"] == "fixed_validation_windows_v1"
        and item["validation_fingerprint"] == resumed["validation_fingerprint"]
        for item in current_metrics
    )
    assert archived_metrics
    assert all(
        item["validation_fingerprint"] == old_validation_fingerprint
        for item in archived_metrics
    )

def test_plain_text_corpora_create_assistant_targets_and_short_windows(tmp_path) -> None:
    text_path = tmp_path / "notes.txt"
    text_path.write_text(
        "Plants need light for photosynthesis.\n"
        "Water and carbon dioxide are raw materials.\n",
        encoding="utf-8",
    )
    plain_texts = load_training_texts(text_path)

    jsonl_path = tmp_path / "notes.jsonl"
    jsonl_path.write_text(
        json.dumps({"text": "Chlorophyll absorbs light energy."}) + "\n"
        + json.dumps("Leaves exchange gases through stomata.") + "\n",
        encoding="utf-8",
    )
    jsonl_texts = load_training_texts(jsonl_path)
    texts = plain_texts + jsonl_texts

    assert len(texts) == 4
    for text in texts:
        token_ids = BPETokenizer().encode(text)
        mask = assistant_target_mask(torch.tensor(token_ids, dtype=torch.long))
        assert mask.any()

    tokenizer = BPETokenizer().fit(texts, vocab_size=320, min_frequency=1)
    tokens, mask, starts = encode_training_corpus(texts, tokenizer, block_size=192)

    assert starts.numel() == 4
    assert len(tokens) >= 4 * 194
    for start in starts.tolist():
        assert mask[start + 1 : start + 193].any()


def test_balanced_sampling_gives_short_conversations_equal_chance() -> None:
    from atlas_ai.train import sample_window_starts

    # Conversation 0 has 1 window; conversation 1 has 99 windows.
    valid_starts = torch.arange(100, dtype=torch.long)
    groups = [(0, 1), (1, 100)]
    torch.manual_seed(0)
    picks = sample_window_starts(
        valid_starts,
        batch_size=1000,
        conversation_groups=groups,
        sampling_mode="balanced",
    )
    short_hits = int((picks == 0).sum().item())
    # Balanced sampling targets ~500; allow wide variance bounds.
    assert 350 <= short_hits <= 650


def test_atlas_v2_training_and_streaming_reply(tmp_path) -> None:
    data_path = tmp_path / "tiny.jsonl"
    _write_tiny_corpus(data_path)
    checkpoint_dir = tmp_path / "checkpoint_v2"

    train(_tiny_args(data_path, checkpoint_dir, 2, ["--architecture", "atlas_v2"]))
    model, tokenizer, device, step = load_checkpoint(checkpoint_dir, "cpu")
    assert model.config.architecture == "atlas_v2"
    assert step == 2

    chunks: list[str] = []
    answer = reply(
        model,
        tokenizer,
        device,
        [{"role": "user", "content": "Hello Atlas"}],
        max_new_tokens=6,
        temperature=0.0,
        top_k=0,
        no_repeat_ngram_size=3,
        on_token=chunks.append,
    )
    assert isinstance(answer, str)
    assert "".join(chunks).strip() == answer


def test_unlikelihood_loss_penalizes_repeats_and_exempts_true_target() -> None:
    from atlas_ai.train import compute_unlikelihood_loss

    input_ids = torch.tensor([[10, 11, 12, 13]])
    targets = torch.tensor([[11, 14, 15, 16]])
    logits = torch.zeros((1, 4, 32))
    # Encourage repeating token 10 at position 1 (where target is 14).
    logits[0, 1, 10] = 5.0
    loss_repeating = compute_unlikelihood_loss(logits, input_ids, targets, window=4)

    logits_clean = torch.zeros((1, 4, 32))
    logits_clean[0, 1, 14] = 5.0
    loss_clean = compute_unlikelihood_loss(logits_clean, input_ids, targets, window=4)

    assert torch.isfinite(loss_repeating) and loss_repeating.item() > 0.0
    assert torch.isfinite(loss_clean)
    assert loss_repeating.item() > loss_clean.item()

    # All-ignored targets yield zero loss safely.
    ignored = torch.full_like(targets, -100)
    assert compute_unlikelihood_loss(logits, input_ids, ignored, window=4).item() == 0.0


def test_two_stage_lm_pretrain_then_sft_init_from(tmp_path) -> None:
    pretrain_path = tmp_path / "pretrain.jsonl"
    pretrain_docs = [
        {"text": "Japan is in East Asia. The capital of Japan is Tokyo. " * 2},
        {"text": "France is in Europe. The capital of France is Paris. " * 2},
        {"text": "Plants use sunlight for photosynthesis to make glucose. " * 2},
        {"text": "Atoms contain protons, neutrons, and electrons inside them. " * 2},
    ]
    pretrain_path.write_text(
        "\n".join(json.dumps(doc) for doc in pretrain_docs * 4),
        encoding="utf-8",
    )
    sft_path = tmp_path / "sft.jsonl"
    _write_tiny_corpus(sft_path)

    stage1_dir = tmp_path / "stage1"
    stage2_dir = tmp_path / "stage2"

    train(
        _tiny_args(
            pretrain_path,
            stage1_dir,
            2,
            [
                "--objective", "lm",
                "--architecture", "atlas_v2",
                "--tokenizer-extra-data", str(sft_path),
            ],
        )
    )
    stage1_payload = torch.load(
        stage1_dir / "atlas.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert stage1_payload["loss_mode"] == "lm_pretrain_v1"

    train(
        _tiny_args(
            sft_path,
            stage2_dir,
            2,
            [
                "--objective", "sft",
                "--architecture", "atlas_v2",
                "--init-from", str(stage1_dir / "best"),
            ],
        )
    )
    stage2_payload = torch.load(
        stage2_dir / "atlas.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert stage2_payload["loss_mode"] == "assistant_context_windows_v3"
    assert stage2_payload["step"] == 2
    assert stage2_payload["tokenizer"] == stage1_payload["tokenizer"]



