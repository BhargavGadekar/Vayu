"""Stage 2: Supervised Chat Fine-Tuning (SFT) for Vayu-28M with assistant-only loss masking."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from src.generate import chat_complete
from src.model import VayuForCausalLM, cast_model_dtype, load_vayu_model, save_checkpoint
from src.prepare_data import VAYU_IDENTITY_CONVOS
from src.tokenizer_utils import encode_sft_conversation, load_tokenizer, special_token_ids
from src.train_common import (
    append_jsonl,
    benchmark_throughput_steps,
    build_cosine_warmup_schedule,
    load_json_config,
    make_compiled_step,
    reset_jsonl,
)


def build_identity_arrays(tokenizer, max_seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode Vayu Edge-AI identity dialogues into padded arrays for clean replay mixing."""
    pad_id = special_token_ids(tokenizer)["<|pad|>"]
    items = [encode_sft_conversation(tokenizer, c, max_seq_len=max_seq_len) for c in VAYU_IDENTITY_CONVOS]
    items = [it for it in items if it is not None]
    ids_arr = np.full((len(items), max_seq_len), pad_id, dtype=np.uint16)
    mask_arr = np.zeros((len(items), max_seq_len), dtype=np.uint8)
    for i, (tids, lmask) in enumerate(items):
        ids_arr[i, : len(tids)] = np.array(tids, dtype=np.uint16)
        mask_arr[i, : len(tids)] = np.array(lmask, dtype=np.uint8)
    return ids_arr, mask_arr


def sample_sft_batch(
    ids_arr: np.ndarray,
    mask_arr: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    id_arrays: tuple[np.ndarray, np.ndarray] | None = None,
    identity_ratio: float = 0.0,
) -> tuple[mx.array, mx.array, mx.array]:
    """Sample a mini-batch of padded ChatML turns with shifted targets and loss masks."""
    n_id = int(round(batch_size * identity_ratio)) if id_arrays is not None and identity_ratio > 0 else 0
    n_main = batch_size - n_id
    idx = rng.integers(0, ids_arr.shape[0], size=n_main)
    seq = ids_arr[idx].astype(np.int32)
    mask = mask_arr[idx].astype(np.float32)

    if n_id > 0 and id_arrays is not None:
        id_ids, id_mask = id_arrays
        pick = rng.integers(0, id_ids.shape[0], size=n_id)
        seq = np.concatenate([seq, id_ids[pick].astype(np.int32)], axis=0)
        mask = np.concatenate([mask, id_mask[pick].astype(np.float32)], axis=0)

    x = mx.array(seq[:, :-1], dtype=mx.int32)
    y = mx.array(seq[:, 1:], dtype=mx.int32)
    # Target mask aligns with target token y = seq[:, 1:]
    y_mask = mx.array(mask[:, 1:], dtype=mx.float32)
    return x, y, y_mask


def masked_cross_entropy(
    model: VayuForCausalLM,
    x: mx.array,
    y: mx.array,
    y_mask: mx.array,
) -> mx.array:
    """Compute cross-entropy loss ONLY over assistant response tokens."""
    logits = model(x)
    per_tok_loss = nn.losses.cross_entropy(logits, y, reduction="none").astype(mx.float32)
    denom = mx.maximum(mx.sum(y_mask), 1.0)
    return mx.sum(per_tok_loss * y_mask) / denom


def evaluate_sft_val(
    model: VayuForCausalLM,
    val_ids: np.ndarray,
    val_mask: np.ndarray,
    batch_size: int,
    eval_batches: int = 12,
) -> float:
    """Evaluate SFT assistant-only loss on validation dialogues."""
    rng = np.random.default_rng(777)
    losses = []
    for _ in range(eval_batches):
        x, y, ym = sample_sft_batch(val_ids, val_mask, batch_size, rng)
        logits = model(x)
        per_tok = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
        loss = mx.sum(per_tok * ym) / mx.maximum(mx.sum(ym), 1.0)
        mx.eval(loss)
        losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Chat SFT for Vayu-28M in MLX.")
    parser.add_argument("--config", default="configs/vayu_28m.json")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--base-weights", default="", help="Path to Stage 1 pretrained (or SFT resume) checkpoint.")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--target-minutes", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.0, help="Optional learning rate override.")
    parser.add_argument("--identity-ratio", type=float, default=0.06, help="Fraction of batch mixed with Vayu Edge-AI identity dialogues.")
    args = parser.parse_args()

    cfg = load_json_config(args.config)
    sft_cfg = cfg["sft"]
    art = Path(args.artifacts_dir)

    base_path = Path(args.base_weights) if args.base_weights else (art / "checkpoints" / "pretrain" / "best.safetensors")
    if not base_path.exists():
        base_path = art / "checkpoints" / "pretrain" / "latest.safetensors"

    model = load_vayu_model(base_path, config_path=args.config)
    model = cast_model_dtype(model, sft_cfg["dtype"])
    tokenizer = load_tokenizer(art / "tokenizer.json")

    tr_npz = np.load(art / "data" / "sft_train.npz")
    va_npz = np.load(art / "data" / "sft_val.npz")
    tr_ids, tr_mask = tr_npz["input_ids"], tr_npz["loss_mask"]
    va_ids, va_mask = va_npz["input_ids"], va_npz["loss_mask"]

    target_mins = args.target_minutes if args.target_minutes > 0 else sft_cfg["target_minutes"]
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps, est_tps = benchmark_throughput_steps(
            arch_cfg=model.config,
            batch_size=sft_cfg["batch_size"],
            seq_len=sft_cfg["seq_len"] - 1,
            dtype_name=sft_cfg["dtype"],
            target_minutes=target_mins,
            configured_max_steps=sft_cfg["max_steps"],
        )
        print(f"[sft] M5 benchmark: {est_tps:,.0f} tok/s -> calibrated {total_steps:,} steps (~{target_mins:.1f} min)")

    max_lr = args.lr if args.lr > 0 else sft_cfg["learning_rate"]
    min_lr = max_lr * 0.1 if args.lr > 0 else sft_cfg["min_lr"]
    lr_schedule = build_cosine_warmup_schedule(
        max_lr=max_lr,
        min_lr=min_lr,
        warmup_steps=min(sft_cfg["warmup_steps"], max(5, total_steps // 6)),
        total_steps=total_steps,
    )
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=sft_cfg["weight_decay"])
    step_fn, state = make_compiled_step(model, optimizer, masked_cross_entropy, grad_clip=sft_cfg["grad_clip"])

    id_arrays = build_identity_arrays(tokenizer, max_seq_len=model.config.max_seq_len)
    log_path = art / "metrics" / "sft_log.jsonl"
    step_offset = 0
    if not args.base_weights:
        reset_jsonl(log_path)
    else:
        import json
        meta_path = base_path.parent / "model_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("stage") == "sft":
                step_offset = int(meta.get("step", 0))
    ckpt_dir = art / "checkpoints" / "sft"

    rng = np.random.default_rng(2026)
    best_val = float("inf")
    t_run_start = time.perf_counter()
    t_win = t_run_start
    running_loss = 0.0

    for step in range(1, total_steps + 1):
        x, y, ym = sample_sft_batch(
            tr_ids,
            tr_mask,
            sft_cfg["batch_size"],
            rng,
            id_arrays=id_arrays,
            identity_ratio=args.identity_ratio,
        )
        loss, grad_norm = step_fn(x, y, ym)
        mx.eval(loss, grad_norm, state)
        loss_val = float(loss.item())
        running_loss += loss_val

        if step % 25 == 0 or step == 1 or step == total_steps:
            now = time.perf_counter()
            steps_win = 1 if step == 1 else (step % 25 or 25)
            avg_loss = running_loss / steps_win if step > 1 else loss_val
            running_loss = 0.0
            t_win = now
            elapsed_min = (now - t_run_start) / 60.0
            lr_now = float(lr_schedule(step - 1))
            print(f"sft {step:4d}/{total_steps} | loss {avg_loss:.4f} | lr {lr_now:.2e} | {elapsed_min:.1f}m")
            append_jsonl(
                log_path,
                {
                    "stage": "sft",
                    "step": step_offset + step,
                    "train_loss": round(avg_loss, 4),
                    "lr": lr_now,
                    "elapsed_min": round(elapsed_min, 2),
                },
            )

        if step % sft_cfg["eval_interval"] == 0 or step == total_steps:
            val_loss = evaluate_sft_val(model, va_ids, va_mask, sft_cfg["batch_size"])
            print(f"  [sft eval] step {step_offset + step} | val_loss {val_loss:.4f} | ppl {math.exp(min(val_loss, 20)):.2f}")
            append_jsonl(
                log_path,
                {"stage": "sft_eval", "step": step_offset + step, "val_loss": round(val_loss, 4)},
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    model,
                    ckpt_dir,
                    filename="vayu_28m_sft.safetensors",
                    extra_meta={"stage": "sft", "step": step_offset + step, "val_loss": val_loss},
                )
            reply, stats = chat_complete(
                model,
                tokenizer,
                [{"role": "user", "content": "Who are you and what is edge AI?"}],
                max_new_tokens=64,
                temperature=0.6,
            )
            print(f"  [sft sample] {reply!r} ({stats['tokens_per_sec']} tok/s)")

        if args.max_steps == 0 and (time.perf_counter() - t_run_start) > (target_mins + 1.0) * 60.0 and step >= 100:
            print(f"[sft] Time budget reached at step {step}; saving checkpoint cleanly.")
            break

    save_checkpoint(
        model,
        ckpt_dir,
        filename="vayu_28m_sft_latest.safetensors",
        extra_meta={"stage": "sft", "step": step, "best_val_loss": best_val},
    )
    print(f"[sft] Finished in {(time.perf_counter() - t_run_start)/60:.2f}m | best_val_loss={best_val:.4f}")


if __name__ == "__main__":
    main()
