"""Shared training utilities for Vayu-28M (schedules, compiled steps, checkpointing, logging)."""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from src.model import VayuConfig, VayuForCausalLM, cast_model_dtype


def load_json_config(path: str | Path) -> dict:
    """Load the JSON project configuration file."""
    return json.loads(Path(path).read_text())


def append_jsonl(path: str | Path, record: dict) -> None:
    """Append one metrics record as a JSON line."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def reset_jsonl(path: str | Path) -> None:
    """Clear an existing JSONL log file at the start of a fresh run."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")


def build_cosine_warmup_schedule(
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> Callable:
    """Create a linear warmup -> cosine decay learning rate schedule."""
    warmup_steps = max(1, min(warmup_steps, max(1, total_steps // 5)))
    decay_steps = max(1, total_steps - warmup_steps)
    warmup = optim.linear_schedule(1e-7, max_lr, steps=warmup_steps)
    cosine = optim.cosine_decay(max_lr, decay_steps=decay_steps, end=min_lr)
    return optim.join_schedules([warmup, cosine], boundaries=[warmup_steps])


def make_compiled_step(
    model: VayuForCausalLM,
    optimizer: optim.Optimizer,
    loss_fn: Callable,
    grad_clip: float = 1.0,
):
    """Build a compiled MLX forward + backward + optimizer update function."""
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step_fn(*batch):
        loss, grads = loss_and_grad(model, *batch)
        grads, grad_norm = optim.clip_grad_norm(grads, grad_clip)
        optimizer.update(model, grads)
        return loss, grad_norm

    return step_fn, state


def benchmark_throughput_steps(
    arch_cfg: VayuConfig,
    batch_size: int,
    seq_len: int,
    dtype_name: str,
    target_minutes: float,
    configured_max_steps: int,
    bench_steps: int = 8,
) -> tuple[int, float]:
    """Measure Apple Silicon M5 throughput cleanly on a throwaway model before training."""
    probe_model = cast_model_dtype(VayuForCausalLM(arch_cfg), dtype_name)
    probe_opt = optim.AdamW(learning_rate=1e-4, weight_decay=0.0)

    def probe_loss(m, x, y):
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    step_fn, state = make_compiled_step(probe_model, probe_opt, probe_loss, grad_clip=1.0)
    x = mx.random.randint(0, arch_cfg.vocab_size, (batch_size, seq_len), dtype=mx.int32)
    y = mx.random.randint(0, arch_cfg.vocab_size, (batch_size, seq_len), dtype=mx.int32)

    # Warmup compile
    l, gn = step_fn(x, y)
    mx.eval(l, gn, state)

    t0 = time.perf_counter()
    for _ in range(bench_steps):
        l, gn = step_fn(x, y)
        mx.eval(l, gn, state)
    dt = max(time.perf_counter() - t0, 1e-4)

    tokens_per_sec = (bench_steps * batch_size * seq_len) / dt
    steps_per_sec = bench_steps / dt
    # Reserve ~10% headroom for periodic validation eval, checkpointing, and Air thermal settling
    budget_steps = max(50, int(target_minutes * 60.0 * steps_per_sec * 0.90))
    chosen_steps = min(configured_max_steps, budget_steps)
    del probe_model, probe_opt, step_fn, state
    mx.clear_cache()
    return chosen_steps, tokens_per_sec
