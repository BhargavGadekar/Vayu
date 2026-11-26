"""Stage 1: Pretraining Vayu-28M from scratch on Hugging Face Cosmopedia + TinyStories in MLX."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from src.generate import stream_generate
from src.model import VayuConfig, VayuForCausalLM, cast_model_dtype, count_parameters, save_checkpoint
from src.tokenizer_utils import load_tokenizer
from src.train_common import (
    append_jsonl,
    benchmark_throughput_steps,
    build_cosine_warmup_schedule,
    load_json_config,
    make_compiled_step,
    reset_jsonl,
)


def sample_batch(tokens_mmap: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator):
    """Draw a random batch of (input_ids, target_ids) shifted by 1 token."""
    max_start = len(tokens_mmap) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([tokens_mmap[s : s + seq_len] for s in starts]).astype(np.int32)
    y_np = np.stack([tokens_mmap[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int32)
    return mx.array(x_np, dtype=mx.int32), mx.array(y_np, dtype=mx.int32)


def evaluate_val_loss(
    model: VayuForCausalLM,
    val_tokens: np.memmap,
    batch_size: int,
    seq_len: int,
    eval_batches: int = 16,
) -> float:
    """Compute average validation cross-entropy loss over deterministic slices."""
    rng = np.random.default_rng(1234)
    losses = []
    for _ in range(eval_batches):
        x, y = sample_batch(val_tokens, batch_size, seq_len, rng)
        logits = model(x)
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")
        mx.eval(loss)
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Pretraining for Vayu-28M in MLX.")
    parser.add_argument("--config", default="configs/vayu_28m.json")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--max-steps", type=int, default=0, help="Override calibrated max steps (0 = auto-fit time budget).")
    parser.add_argument("--target-minutes", type=float, default=0.0, help="Override target pretrain duration in minutes.")
    args = parser.parse_args()

    cfg = load_json_config(args.config)
    arch = VayuConfig(**cfg["architecture"])
    pt_cfg = cfg["pretrain"]
    art = Path(args.artifacts_dir)

    train_tokens = np.memmap(art / "data" / "pretrain_train.bin", dtype=np.uint16, mode="r")
    val_tokens = np.memmap(art / "data" / "pretrain_val.bin", dtype=np.uint16, mode="r")
    tokenizer = load_tokenizer(art / "tokenizer.json")

    target_mins = args.target_minutes if args.target_minutes > 0 else pt_cfg["target_minutes"]
    if args.max_steps > 0:
        total_steps = args.max_steps
        est_tps = 0.0
    else:
        total_steps, est_tps = benchmark_throughput_steps(
            arch_cfg=arch,
            batch_size=pt_cfg["batch_size"],
            seq_len=pt_cfg["seq_len"],
            dtype_name=pt_cfg["dtype"],
            target_minutes=target_mins,
            configured_max_steps=pt_cfg["max_steps"],
        )
        print(f"[pretrain] M5 benchmark: {est_tps:,.0f} tok/s -> calibrated {total_steps:,} steps (~{target_mins:.1f} min)")

    model = cast_model_dtype(VayuForCausalLM(arch), pt_cfg["dtype"])
    print(f"[pretrain] Initialized Vayu-28M ({count_parameters(model):,} params, dtype={pt_cfg['dtype']})")

    lr_schedule = build_cosine_warmup_schedule(
        max_lr=pt_cfg["learning_rate"],
        min_lr=pt_cfg["min_lr"],
        warmup_steps=pt_cfg["warmup_steps"],
        total_steps=total_steps,
    )
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=pt_cfg["weight_decay"])

    def pretrain_loss(m: VayuForCausalLM, x: mx.array, y: mx.array) -> mx.array:
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    step_fn, state = make_compiled_step(model, optimizer, pretrain_loss, grad_clip=pt_cfg["grad_clip"])

    log_path = art / "metrics" / "pretrain_log.jsonl"
    reset_jsonl(log_path)
    ckpt_dir = art / "checkpoints" / "pretrain"

    rng = np.random.default_rng(42)
    tokens_per_step = pt_cfg["batch_size"] * pt_cfg["seq_len"]
    best_val_loss = float("inf")
    t_run_start = time.perf_counter()
    t_window = t_run_start
    running_loss = 0.0

    for step in range(1, total_steps + 1):
        x, y = sample_batch(train_tokens, pt_cfg["batch_size"], pt_cfg["seq_len"], rng)
        loss, grad_norm = step_fn(x, y)
        mx.eval(loss, grad_norm, state)
        loss_val = float(loss.item())
        running_loss += loss_val

        if step % 25 == 0 or step == 1 or step == total_steps:
            now = time.perf_counter()
            dt = max(now - t_window, 1e-4)
            steps_in_win = 1 if step == 1 else (step % 25 or 25)
            avg_loss = running_loss / steps_in_win if step > 1 else loss_val
            running_loss = 0.0
            t_window = now
            elapsed_min = (now - t_run_start) / 60.0
            tps = (steps_in_win * tokens_per_step) / dt
            lr_now = float(lr_schedule(step - 1))
            print(
                f"step {step:4d}/{total_steps} | loss {avg_loss:.4f} | ppl {math.exp(min(avg_loss, 20)):.1f} "
                f"| lr {lr_now:.2e} | {tps:,.0f} tok/s | {elapsed_min:.1f}m"
            )
            append_jsonl(
                log_path,
                {
                    "stage": "pretrain",
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "train_loss": round(avg_loss, 4),
                    "lr": lr_now,
                    "tokens_per_sec": round(tps, 1),
                    "elapsed_min": round(elapsed_min, 2),
                },
            )

        if step % pt_cfg["eval_interval"] == 0 or step == total_steps:
            val_loss = evaluate_val_loss(model, val_tokens, pt_cfg["batch_size"], pt_cfg["seq_len"])
            val_ppl = math.exp(min(val_loss, 20))
            print(f"  [eval] step {step} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}")
            append_jsonl(
                log_path,
                {
                    "stage": "pretrain_eval",
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 2),
                },
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    ckpt_dir,
                    filename="best.safetensors",
                    extra_meta={"stage": "pretrain", "step": step, "val_loss": val_loss},
                )
            sample = "".join(
                c.text for c in stream_generate(model, tokenizer, "Edge artificial intelligence allows", max_new_tokens=45, temperature=0.7)
            )
            print(f"  [sample] Edge artificial intelligence allows{sample!r}")

        if step % pt_cfg["save_interval"] == 0 or step == total_steps:
            save_checkpoint(
                model,
                ckpt_dir,
                filename="latest.safetensors",
                extra_meta={"stage": "pretrain", "step": step, "best_val_loss": best_val_loss},
            )

        # Hard safety stop if thermal throttling pushes slightly past target time + 1.5 min
        if args.max_steps == 0 and (time.perf_counter() - t_run_start) > (target_mins + 1.5) * 60.0 and step >= 200:
            print(f"[pretrain] Time budget reached at step {step}; saving final checkpoint cleanly.")
            save_checkpoint(
                model,
                ckpt_dir,
                filename="latest.safetensors",
                extra_meta={"stage": "pretrain", "step": step, "best_val_loss": best_val_loss},
            )
            break

    print(f"[pretrain] Finished in {(time.perf_counter() - t_run_start)/60:.2f}m | best_val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
