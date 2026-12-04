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
