"""Evaluate Vayu-28M (BF16 vs INT4 quantized), measure Edge AI metrics, and export 4-bit weights."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from src.generate import chat_complete
from src.model import count_parameters, load_vayu_model, save_checkpoint
from src.tokenizer_utils import load_tokenizer
from src.train_common import load_json_config
from src.train_sft import evaluate_sft_val


def measure_pretrain_perplexity(model, val_bin_path: Path, batch_size: int = 8, seq_len: int = 512) -> float:
    """Compute validation perplexity on held-out pretrain shard."""
    if not val_bin_path.exists():
        return 0.0
    val_tokens = np.memmap(val_bin_path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(99)
    max_start = len(val_tokens) - seq_len - 1
    losses = []
    for _ in range(12):
        starts = rng.integers(0, max_start, size=batch_size)
        x = mx.array(np.stack([val_tokens[s : s + seq_len] for s in starts]).astype(np.int32), dtype=mx.int32)
        y = mx.array(np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int32), dtype=mx.int32)
        loss = nn.losses.cross_entropy(model(x).astype(mx.float32), y, reduction="mean")
        mx.eval(loss)
        losses.append(float(loss.item()))
    return math.exp(min(sum(losses) / len(losses), 20.0))


def benchmark_model_variant(model, tokenizer, sft_val_path: Path, val_bin_path: Path) -> dict:
    """Measure RAM, perplexity, TTFT, and decode speed for a loaded model variant."""
    mx.reset_peak_memory()
    prompts = [
        "Explain how edge AI works on a laptop.",
        "Who are you?",
        "Write two short tips for saving battery on mobile devices.",
    ]
    speeds = []
    ttfts = []
    sample_outputs = []
    for p in prompts:
        reply, stats = chat_complete(model, tokenizer, [{"role": "user", "content": p}], max_new_tokens=96, temperature=0.6)
        speeds.append(stats["tokens_per_sec"])
        ttfts.append(stats["ttft_ms"])
        sample_outputs.append({"prompt": p, "response": reply, **stats})

    sft_val_loss = 0.0
    if sft_val_path.exists():
        va_npz = np.load(sft_val_path)
        sft_val_loss = evaluate_sft_val(model, va_npz["input_ids"], va_npz["loss_mask"], batch_size=8, eval_batches=8)

    pt_ppl = measure_pretrain_perplexity(model, val_bin_path)
    peak_mem_mb = mx.get_peak_memory() / (1024 * 1024)
    active_mem_mb = mx.get_active_memory() / (1024 * 1024)

    return {
        "avg_tokens_per_sec": round(sum(speeds) / len(speeds), 1),
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2),
        "active_memory_mb": round(active_mem_mb, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
        "sft_val_loss": round(sft_val_loss, 4),
        "pretrain_val_ppl": round(pt_ppl, 2),
        "samples": sample_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BF16 Vayu-28M and export 4-bit Edge Quantized model.")
    parser.add_argument("--config", default="configs/vayu_28m.json")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--weights", default="")
    args = parser.parse_args()

    cfg = load_json_config(args.config)
    q_cfg = cfg["quantize"]
    art = Path(args.artifacts_dir)

    sft_weights = Path(args.weights) if args.weights else (art / "checkpoints" / "sft" / "vayu_28m_sft.safetensors")
    if not sft_weights.exists():
        sft_weights = art / "checkpoints" / "sft" / "vayu_28m_sft_latest.safetensors"

    tokenizer = load_tokenizer(art / "tokenizer.json")
    sft_val_path = art / "data" / "sft_val.npz"
    val_bin_path = art / "data" / "pretrain_val.bin"

    print(f"[eval] Loading BF16 model from {sft_weights}...")
    bf16_model = load_vayu_model(sft_weights, config_path=args.config)
    num_params = count_parameters(bf16_model)
    bf16_disk_mb = sft_weights.stat().st_size / (1024 * 1024)
    bf16_metrics = benchmark_model_variant(bf16_model, tokenizer, sft_val_path, val_bin_path)
    bf16_metrics["disk_size_mb"] = round(bf16_disk_mb, 2)

    # Quantize to 4-bit affine format for edge deployment
    print(f"[quantize] Converting to {q_cfg['bits']}-bit (group_size={q_cfg['group_size']})...")
    nn.quantize(bf16_model, group_size=q_cfg["group_size"], bits=q_cfg["bits"])
    mx.eval(bf16_model.parameters())

    q_dir = art / "checkpoints" / "quantized"
    q_weights = save_checkpoint(
        bf16_model,
        q_dir,
        filename="vayu_28m_int4.safetensors",
        extra_meta={"quantization": q_cfg},
    )
    del bf16_model
    mx.clear_cache()

    int4_model = load_vayu_model(
        q_weights,
        config_path=args.config,
        quantized_bits=q_cfg["bits"],
        quantized_group_size=q_cfg["group_size"],
    )
    int4_disk_mb = q_weights.stat().st_size / (1024 * 1024)
    int4_metrics = benchmark_model_variant(int4_model, tokenizer, sft_val_path, val_bin_path)
    int4_metrics["disk_size_mb"] = round(int4_disk_mb, 2)

    report = {
        "model_name": cfg["model_name"],
        "parameters": num_params,
        "compression_ratio": round(bf16_disk_mb / max(int4_disk_mb, 0.01), 2),
        "bf16": bf16_metrics,
        "int4": int4_metrics,
    }

    report_path = art / "metrics" / "benchmark_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[eval] Saved benchmark report to {report_path}")
    print(
        f"  BF16: {bf16_disk_mb:.2f} MB | {bf16_metrics['avg_tokens_per_sec']} tok/s | "
        f"SFT loss {bf16_metrics['sft_val_loss']}"
    )
    print(
        f"  INT4: {int4_disk_mb:.2f} MB | {int4_metrics['avg_tokens_per_sec']} tok/s | "
        f"SFT loss {int4_metrics['sft_val_loss']} ({report['compression_ratio']}x smaller)"
    )


if __name__ == "__main__":
    main()
