<div align="center">

# ATLAS

### A language model built from zero. No borrowed brain.

**A small, transparent, trainable conversational AI — built by KernelGhost-gif.**

[![CI](https://github.com/KernelGhost-gif/atlas-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KernelGhost-gif/atlas-ai/actions/workflows/ci.yml)
[![Train](https://img.shields.io/badge/Actions-train%20Atlas-7c3aed)](https://github.com/KernelGhost-gif/atlas-ai/actions/workflows/train.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-native%20implementation-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

Atlas is an experiment in building a conversational language model from first principles. Its tokenizer is learned from the training corpus. Its decoder-only Transformer is implemented in PyTorch. Every model parameter starts from random initialization and learns by predicting the next token.

There is no pretrained model hidden underneath. No hosted LLM API. No intent-to-response table. At inference time, Atlas samples tokens from its own learned probability distribution.

> **Important:** the source code is the model, not a trained brain. A newly initialized Atlas checkpoint does not know language. Train it on conversation data before expecting useful replies. The included GitHub Actions workflow provides a reproducible training route.

## The idea

| Learn text | Learn patterns | Generate language |
|:---:|:---:|:---:|
| **Byte-level BPE** | **Causal Transformer** | **Autoregressive decoding** |
| Vocabulary learned from data | Attention + feed-forward blocks | One token at a time |

```mermaid
flowchart TD
    A[Conversation dataset] --> B[Conversation serializer]
    B --> C[Train a byte-level BPE tokenizer]
    C --> D[Encode conversations]
    D --> E[Randomly initialized Atlas Transformer]
    E --> F[Next-token prediction]
    F --> G[AdamW + gradient clipping]
    G --> E
    E --> H[Model checkpoint + tokenizer]
    H --> I[Atlas chat]
    I --> J[Context-aware generated reply]
```

## What is built

| Component | Implementation |
|---|---|
| Tokenizer | Corpus-trained byte-level BPE; no downloaded vocabulary |
| Model | Decoder-only Transformer with causal self-attention |
| Attention | PyTorch scaled dot-product attention with causal masking |
| Language objective | Next-token cross-entropy |
| Optimizer | AdamW, warm-up/cosine learning-rate schedule, gradient clipping |
| Checkpoints | Model weights, model configuration, tokenizer merges, training step |
| Conversation | Explicit system, user, assistant and end-of-turn tokens |
| Inference | Autoregressive sampling with temperature and top-k filtering |
| Runtime | CPU, CUDA and Apple MPS device selection |
| Automation | CI tests plus a manually launched Actions training job |

## Quick start

### 1. Install

Python 3.10 or newer is required.

```bash
git clone https://github.com/KernelGhost-gif/atlas-ai.git
cd atlas-ai
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[runtime,dev]"
```

For an NVIDIA GPU, install the PyTorch build appropriate for your CUDA version using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install Atlas with `pip install -e ".[dev]"`.

### 2. Prepare conversation data

Atlas accepts JSONL, JSON or plain-text corpora. A JSONL row can contain a `messages` array:

```json
{"messages":[
  {"role":"user","content":"Why is the sky blue?"},
  {"role":"assistant","content":"Sunlight is scattered by molecules in the atmosphere..."}
]}
```

The training workflow can prepare a streaming subset of [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) for you. Its maintainers declare the dataset MIT-licensed on the dataset card. Review the source terms and attribution before redistributing data or trained weights.

To prepare it locally:

```bash
pip install "datasets>=3.0"
python -m atlas_ai.prepare_data --output data/ultrachat.jsonl --limit 3000
```

You can also provide your own lawful, appropriately licensed data. Atlas does not bundle conversation data or silently download it during inference.

### 3. Train Atlas from random initialization

```bash
python -m atlas_ai.train --data data/ultrachat.jsonl --output checkpoints/atlas --steps 3000 --vocab-size 512 --block-size 128 --n-embd 128 --n-layer 4 --n-head 4 --batch-size 8
```

The log reports training and validation loss. A decreasing loss is evidence that the model is learning to predict the training distribution; it is not, by itself, proof of good conversation quality.

### 4. Talk to Atlas

```bash
python -m atlas_ai.chat --checkpoint checkpoints/atlas
```

Type a message and press Enter. Use `/reset` to clear the context and `/exit` to leave.

You can also generate a single reply from a prompt:

```bash
python -m atlas_ai.chat --checkpoint checkpoints/atlas --prompt "Explain how a neural network learns."
```

Atlas remembers earlier turns in the current terminal session. Its responses are generated by the trained model, not selected from prewritten replies.

## Train with GitHub Actions

The repository has two workflows:

**CI — every push to main and every pull request**

- Checks source quality with Ruff.
- Runs tokenizer, attention, generation and training tests.
- Performs a short CPU training run from randomly initialized weights.
- Saves and reloads a checkpoint, then verifies generation.

**Automatic bootstrap training — after CI passes on main**

A successful CI run automatically starts the training workflow. It streams up to 3,000 UltraChat conversations, trains the randomly initialized default-size model for 3,000 optimizer updates, generates a test response, and uploads an `atlas-checkpoint` artifact. This happens without a manual trigger.

**Train Atlas — manual, longer experiments**

1. Open **Actions → Train Atlas**.
2. Select **Run workflow** on `main`.
3. Choose the dataset size, optimizer steps, model width and depth.
4. Start the run and download the `atlas-checkpoint` artifact when it completes.

Both paths use a GitHub-hosted CPU runner. Training can take a long time; model size, data subset and step count affect the result. No secret API key is required. For substantially faster training, adapt the workflow to a properly configured self-hosted GPU runner.

A checkpoint artifact contains:

```text
atlas/
├── atlas.pt          # learned parameters, config and training step
└── tokenizer.json    # tokenizer merge rules
```

Download and extract the artifact, then run:

```bash
python -m atlas_ai.chat --checkpoint ./atlas
```

## Model and training controls

The defaults are intentionally modest so the project is understandable and can be tested on CPU.

| Option | Default | Meaning |
|---|---:|---|
| `--vocab-size` | 512 | Target tokenizer vocabulary |
| `--block-size` | 128 | Maximum context tokens |
| `--n-embd` | 128 | Transformer hidden width |
| `--n-layer` | 4 | Transformer block count |
| `--n-head` | 4 | Attention head count |
| `--batch-size` | 16 | Training examples per step |
| `--steps` | 2000 | Optimizer updates |
| `--learning-rate` | 3e-4 | Peak learning rate |
| `--device` | auto | `cpu`, `cuda`, `mps` or automatic selection |

These are learning-scale settings, not a claim of parity with commercial assistants. Larger context, width, depth and datasets require proportionally more memory and compute. Begin small, inspect loss and generations, then scale deliberately.

## Project layout

```text
atlas-ai/
├── .github/workflows/
│   ├── ci.yml
│   └── train.yml
├── src/atlas_ai/
│   ├── tokenizer.py       # learned byte-level BPE
│   ├── model.py           # Transformer and token generation
│   ├── data.py            # conversation parsing and serialization
│   ├── prepare_data.py    # optional Hugging Face dataset preparation
│   ├── train.py           # training loop and checkpoint writer
│   └── chat.py            # checkpoint loading and chat interface
├── tests/
│   ├── fixtures/
│   └── ...
├── pyproject.toml
└── README.md
```

## Design boundaries

- **From scratch means weights and core model code.** Atlas does not import pretrained weights, a pretrained tokenizer, or another model's architecture implementation.
- **PyTorch is the numerical foundation.** Tensor operations, automatic differentiation and optimized attention kernels are library primitives; the Transformer layers, initialization, objective, optimizer loop and tokenizer training are implemented in this repository.
- **Data is not knowledge magically acquired.** Quality depends on data, training duration, model capacity and evaluation. UltraChat is a practical starting corpus, not a guarantee of factual accuracy.
- **No canned conversational responses.** Tests use fixed inputs to verify the software; the chat runtime generates tokens from the trained model.
- **Not yet a production assistant.** There is no web search, tool execution, retrieval system, safety evaluation suite or large-scale alignment pipeline.

## Roadmap

- [x] Corpus-trained byte-level BPE tokenizer
- [x] Decoder-only Transformer from random initialization
- [x] Causal attention and autoregressive generation
- [x] Conversation format and terminal chat
- [x] Training loop, validation loss and checkpoints
- [x] GitHub Actions CI and manual training workflow
- [ ] Larger curated and independently evaluated training corpus
- [ ] Checkpoint resume and experiment tracking
- [ ] Streaming token output and browser chat UI
- [ ] Evaluation suite for coherence, recall and instruction following
- [ ] Optional self-hosted GPU training

## License and attribution

The Atlas source code is released under the [MIT License](LICENSE).

The optional UltraChat 200k source dataset is separately declared MIT-licensed by its maintainers: [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). Dataset attribution: Ding et al., *Enhancing Chat Language Models by Scaling High-quality Instructional Conversations* (2023), [arXiv:2305.14233](https://arxiv.org/abs/2305.14233). Check source terms and provenance when selecting other corpora.

---

<div align="center">

**ATLAS / KernelGhost-gif**

*Start with random weights. Learn one token at a time.*

</div>
