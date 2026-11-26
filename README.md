# Vayu-28M — Foundational Edge-AI Small Language Model in Apple MLX

[![Vayu-28M CI](https://github.com/BhargavGadekar/Vayu/actions/workflows/ci.yml/badge.svg)](https://github.com/BhargavGadekar/Vayu/actions/workflows/ci.yml)

**Vayu-28M** is a **27,795,968-parameter (~27.8M)** decoder-only Small Language Model (SLM) built **from scratch** in pure **Apple MLX**, designed for fast, private, offline Edge AI deployment.

Trained end-to-end (custom 8K BPE tokenizer + Stage 1 Pretraining + Stage 2 Chat SFT + 4-bit Edge Quantization) in **~25 minutes** on an **Apple M5 MacBook Air (16 GB RAM)**, it shrinks to **14.94 MB** in 4-bit precision and decodes at **>1,000 tokens/sec** locally.

---

## Measured Edge AI Benchmarks (Apple M5 MacBook Air 16 GB)

| Precision | Disk Size | Active Model RAM | Decode Speed | Avg TTFT | SFT Val Loss | Compression |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BF16 (Full)** | `53.02 MB` | `53.02 MB` | `722.2 tok/s` | `2.77 ms` | `2.8954` | `1.00×` |
| **INT4 (Edge 4-bit)** | **`14.94 MB`** | **`15.39 MB`** | **`1,061.9 tok/s`** | **`2.04 ms`** | `2.9084` | **`3.55×` smaller** |

- **Stage 1 Pretraining:** 18.0 minutes (`3,444` steps, ~28.2M tokens from `Cosmopedia-v2` + `TinyStories`), validation loss `9.1250 -> 3.3455` (`ppl 28.38`).
- **Stage 2 Chat SFT:** ~6.9 minutes (`1,135` steps across `Smol-SmolTalk` + `Everyday-Conversations` + Vayu identity replay with assistant-only loss masking), SFT validation loss `3.4205 -> 2.8954`.

---

## Architecture Highlights

| Property | Value | Why for Edge AI |
| :--- | :--- | :--- |
| **Total Parameters** | **27,795,968 (~27.8M)** | Fits comfortably in edge device RAM (~3.2 GB peak during training) |
| **Layers / Hidden Dim** | `n_layers = 8`, `d_model = 512` | Balanced depth & capacity for fast ~25 min training rounds |
| **Attention** | **Grouped-Query Attention (`8Q / 4KV`)** | Cuts runtime KV-cache memory in half |
| **Positional Encoding** | **RoPE (`theta = 10000`)** | Clean relative position generalization via `mx.fast.rope` |
| **MLP & Normalization** | **SwiGLU (`d_ff = 1408`) + RMSNorm** | Modern Llama-3 / SmolLM block layout |
| **Tokenizer** | **Custom 8,192-vocab ByteLevel BPE** | Saves ~21M embedding parameters vs 50k vocabs (`tie_word_embeddings=True`) |
| **Chat Format** | **ChatML (`<\|im_start\|> ... <\|im_end\|>`)** | Clean multi-turn instruction tuning with assistant-only loss masking |

---

## Pipeline Overview

```text
Hugging Face Datasets (Ungated Streaming)
   ├── Stage 0: Custom 8K BPE Tokenizer + uint16 shards (Cosmopedia-v2 65% + TinyStories 35%)
   ├── Stage 1: From-Scratch Pretraining in MLX bfloat16 (~18 min)
   ├── Stage 2: Chat SFT on Smol-SmolTalk + Everyday-Conversations (~7 min, masked loss)
   ├── Stage 3: 4-bit Affine Quantization (nn.quantize, group_size=64)
   └── Demo UI: Offline ChatGPT-style Streaming Web App + OpenAI-compatible /v1/chat/completions
```

---

## Quickstart (Apple Silicon / MLX)

```bash
# 1. Create Python 3.12 environment & install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run the entire pipeline (tests -> HF data -> pretrain -> chat SFT -> 4-bit quantize)
./scripts/run_pipeline.sh

# 3. Launch offline Chat UI + live telemetry dashboard
.venv/bin/uvicorn src.server:app --port 8000
```

Open `http://127.0.0.1:8000` in your browser, or test the offline OpenAI-compatible SDK client:

```bash
.venv/bin/python examples/local_client.py
```

### Why Training Runs Locally while CI Runs on GitHub
GitHub Actions' free hosted runners provide virtualized CPUs without Metal GPU access, making full LLM training ~20–50× slower than local Apple Silicon. Therefore:
- **GitHub Actions (`.github/workflows/ci.yml`)** automatically verifies code integrity on every push using `mx.set_default_device(mx.cpu)` (`pytest`: exact parameter count, KV-cache equivalence, BPE loss masking, 4-bit quantization, compiled training step, and API smoke tests).
- **Full ~25-minute GPU training** runs locally on Apple M5 via `scripts/run_pipeline.sh`.

---

## Learn Every Line in 1–2 Weeks

See [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for a plain-English 14-day study plan mapped file-by-file to `src/` plus an Edge AI Q&A playbook.
