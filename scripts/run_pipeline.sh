#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"

echo "=== [1/5] Running unit tests ==="
"$PYTHON" -m pytest -q

echo "=== [2/5] Preparing Hugging Face datasets & 8K BPE tokenizer ==="
"$PYTHON" -m src.prepare_data --config configs/vayu_28m.json

echo "=== [3/5] Stage 1: Pretraining Vayu-28M in MLX ==="
"$PYTHON" -m src.train_pretrain --config configs/vayu_28m.json

echo "=== [4/5] Stage 2: Chat Instruction SFT in MLX ==="
"$PYTHON" -m src.train_sft --config configs/vayu_28m.json

echo "=== [5/5] Evaluating BF16 vs 4-bit Edge Quantization ==="
"$PYTHON" -m src.eval_quantize --config configs/vayu_28m.json

echo "=== Done! Launch UI with: .venv/bin/uvicorn src.server:app --port 8000 ==="
