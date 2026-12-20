import pytest
import torch

from atlas_ai.model import AtlasModel, ModelConfig


def test_model_forward_and_loss_shapes() -> None:
    model = AtlasModel(
        ModelConfig(vocab_size=300, block_size=32, n_embd=32, n_layer=2, n_head=4)
    )
    tokens = torch.randint(0, 300, (2, 16))
    logits, loss = model(tokens, tokens)

    assert logits.shape == (2, 16, 300)
    assert loss is not None
    assert torch.isfinite(loss)


def test_model_generates_new_tokens() -> None:
    model = AtlasModel(
        ModelConfig(vocab_size=280, block_size=16, n_embd=16, n_layer=1, n_head=2)
    )
    prompt = torch.randint(0, 280, (1, 5))
    generated = model.generate(prompt, max_new_tokens=4, temperature=0)

    assert generated.shape == (1, 4)
    assert torch.all(generated >= 0)
    assert torch.all(generated < 280)


def test_generation_suppresses_reserved_tokens_and_applies_nucleus_sampling() -> None:
    model = AtlasModel(
        ModelConfig(vocab_size=40, block_size=16, n_embd=16, n_layer=1, n_head=2)
    )
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_k=20,
        top_p=0.85,
        repetition_penalty=1.15,
        suppress_token_ids=[7],
    )

    assert generated.shape[1] == 12
    assert not torch.any(generated == 7)


def test_causal_attention_prevents_future_token_leakage() -> None:
    torch.manual_seed(7)
    model = AtlasModel(
        ModelConfig(vocab_size=32, block_size=8, n_embd=16, n_layer=1, n_head=2, dropout=0.0)
    ).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 2, 8, 9]])

    with torch.inference_mode():
        first_logits, _ = model(first)
        future_logits, _ = model(changed_future)

    torch.testing.assert_close(first_logits[:, :2], future_logits[:, :2])


def test_atlas_v2_causal_attention_and_forward_shapes() -> None:
    torch.manual_seed(11)
    model = AtlasModel(
        ModelConfig(
            vocab_size=64,
            block_size=16,
            n_embd=32,
            n_layer=2,
            n_head=4,
            dropout=0.0,
            architecture="atlas_v2",
        )
    ).eval()
    first = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 19, 20]])
    with torch.inference_mode():
        logits_a, loss_a = model(first, first, label_smoothing=0.05)
        logits_b, _ = model(changed_future)

    assert logits_a.shape == (1, 5, 64)
    assert loss_a is not None and torch.isfinite(loss_a)
    torch.testing.assert_close(logits_a[:, :3], logits_b[:, :3])


@pytest.mark.parametrize("architecture", ["atlas_v1", "atlas_v2"])
def test_kv_cache_matches_full_forward_pass(architecture: str) -> None:
    torch.manual_seed(42)
    model = AtlasModel(
        ModelConfig(
            vocab_size=48,
            block_size=16,
            n_embd=16,
            n_layer=2,
            n_head=2,
            dropout=0.0,
            architecture=architecture,
        )
    ).eval()
    tokens = torch.tensor([[2, 5, 7, 11, 13, 17]])

    with torch.inference_mode():
        full_logits, _ = model(tokens)
        prefill_logits, cache = model.forward_with_cache(tokens[:, :4])
        step1_logits, cache = model.forward_with_cache(tokens[:, 4:5], past_kvs=cache)
        step2_logits, _ = model.forward_with_cache(tokens[:, 5:6], past_kvs=cache)
        cached_logits = torch.cat((prefill_logits, step1_logits, step2_logits), dim=1)

    torch.testing.assert_close(full_logits, cached_logits, atol=1e-5, rtol=1e-5)


def test_generate_stream_matches_generate_and_wraps_past_block_size() -> None:
    torch.manual_seed(5)
    model = AtlasModel(
        ModelConfig(
            vocab_size=32,
            block_size=8,
            n_embd=16,
            n_layer=1,
            n_head=2,
            dropout=0.0,
            architecture="atlas_v2",
        )
    ).eval()
    prompt = torch.tensor([[1, 2, 3, 4]])
    direct = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    streamed = torch.cat(
        list(model.generate_stream(prompt, max_new_tokens=10, temperature=0.0)),
        dim=1,
    )
    torch.testing.assert_close(direct, streamed)
    assert direct.shape == (1, 10)


def test_no_repeat_ngram_blocks_degenerate_loops() -> None:
    torch.manual_seed(1)
    model = AtlasModel(
        ModelConfig(
            vocab_size=12,
            block_size=24,
            n_embd=16,
            n_layer=1,
            n_head=2,
            dropout=0.0,
            architecture="atlas_v2",
        )
    ).eval()
    prompt = torch.tensor([[1, 2, 3, 4]])
    out = model.generate(
        prompt,
        max_new_tokens=16,
        temperature=0.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=3,
    )
    seq = torch.cat((prompt, out), dim=1)[0].tolist()
    trigrams = [tuple(seq[i : i + 3]) for i in range(len(seq) - 2)]
    assert len(trigrams) == len(set(trigrams))


def test_parameter_groups_exclude_norms_biases_and_embeddings_from_decay() -> None:
    model = AtlasModel(
        ModelConfig(
            vocab_size=64,
            block_size=16,
            n_embd=16,
            n_layer=2,
            n_head=2,
            architecture="atlas_v2",
        )
    )
    groups = model.parameter_groups(weight_decay=0.1)
    assert len(groups) == 2
    decay_ids = {id(p) for p in groups[0]["params"]}  # type: ignore[union-attr]
    no_decay_ids = {id(p) for p in groups[1]["params"]}  # type: ignore[union-attr]
    assert groups[0]["weight_decay"] == 0.1
    assert groups[1]["weight_decay"] == 0.0
    assert id(model.token_embedding.weight) in no_decay_ids
    assert id(model.final_norm.weight) in no_decay_ids
    assert decay_ids.isdisjoint(no_decay_ids)


def test_dry_penalty_targets_only_repeated_sequence_continuations() -> None:
    from atlas_ai.model import _apply_dry_penalty

    logits = torch.zeros((1, 20))
    # Sequence ends with [3, 4], which previously preceded token 7.
    generated = torch.tensor([[1, 2, 3, 4, 7, 8, 9, 3, 4]])
    _apply_dry_penalty(
        logits,
        generated,
        dry_multiplier=1.0,
        dry_base=1.75,
        dry_allowed_length=2,
        dry_penalty_last_n=32,
    )
    assert logits[0, 7].item() < -0.5
    assert logits[0, 1].item() == 0.0
    assert logits[0, 5].item() == 0.0


def test_min_p_sampling_prunes_low_probability_tail_tokens() -> None:
    from atlas_ai.model import _sample_next_token

    logits = torch.tensor([[10.0, 9.5, -5.0, -5.0, -5.0]])
    torch.manual_seed(0)
    picks = {
        int(
            _sample_next_token(
                logits.clone(), temperature=1.0, top_k=0, top_p=1.0, min_p=0.1
            ).item()
        )
        for _ in range(50)
    }
    assert picks.issubset({0, 1})


