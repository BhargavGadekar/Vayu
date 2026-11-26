"""Autoregressive streaming text & chat generation with KV-caching for Vayu-28M."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import mlx.core as mx
from tokenizers import Tokenizer

from src.model import VayuForCausalLM
from src.tokenizer_utils import EOS_TOKEN, IM_END, format_chatml_prompt


@dataclass
class StreamChunk:
    """One streamed decode step returned by `stream_generate`."""

    text: str
    token_id: int
    finished: bool = False
    tokens_generated: int = 0
    elapsed_s: float = 0.0
    ttft_ms: float = 0.0
    tokens_per_sec: float = 0.0


def sample_next_token(
    logits: mx.array,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.08,
    generated_ids: list[int] | None = None,
) -> int:
    """Sample the next token ID from final-position logits [1, vocab_size]."""
    logits = logits.astype(mx.float32)

    if repetition_penalty != 1.0 and generated_ids:
        recent = list(set(generated_ids[-64:]))
        if recent:
            idx = mx.array(recent, dtype=mx.int32)
            selected = logits[:, idx]
            penalized = mx.where(selected > 0, selected / repetition_penalty, selected * repetition_penalty)
            logits[:, idx] = penalized

    if temperature <= 0.0:
        return int(mx.argmax(logits, axis=-1).item())

    logits = logits / temperature
    probs = mx.softmax(logits, axis=-1)

    if 0.0 < top_p < 1.0:
        # Sort descending, zero out cumulative mass beyond top_p, then re-sample
        sorted_idx = mx.argsort(probs, axis=-1)[:, ::-1]
        sorted_probs = mx.take_along_axis(probs, sorted_idx, axis=-1)
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        # Keep at least the top-1 token
        keep = (cum_probs - sorted_probs) < top_p
        filtered_probs = mx.where(keep, sorted_probs, 0.0)
        filtered_probs = filtered_probs / mx.sum(filtered_probs, axis=-1, keepdims=True)
        picked_pos = int(mx.random.categorical(mx.log(filtered_probs + 1e-10)).item())
        return int(sorted_idx[0, picked_pos].item())

    return int(mx.random.categorical(mx.log(probs + 1e-10)).item())


def stream_generate(
    model: VayuForCausalLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 180,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.08,
    stop_token_strings: tuple[str, ...] = (IM_END, EOS_TOKEN),
) -> Iterator[StreamChunk]:
    """Stream decoded text chunks from a raw or ChatML-formatted prompt."""
    prompt_ids = tokenizer.encode(prompt).ids
    max_seq_len = model.config.max_seq_len
    if len(prompt_ids) >= max_seq_len:
        prompt_ids = prompt_ids[-(max_seq_len - 16) :]

    stop_ids = {
        tid for tok in stop_token_strings if (tid := tokenizer.token_to_id(tok)) is not None
    }

    caches = model.make_caches()
    t_start = time.perf_counter()

    # Prefill prompt in a single parallel pass
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, caches=caches)[:, -1, :]
    mx.eval(logits)

    ttft_ms = (time.perf_counter() - t_start) * 1000.0
    generated: list[int] = []
    prev_decoded = ""

    available_budget = max(1, min(max_new_tokens, max_seq_len - len(prompt_ids)))
    for step in range(available_budget):
        next_id = sample_next_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generated_ids=generated,
        )
        if next_id in stop_ids:
            break

        generated.append(next_id)
        decoded_so_far = tokenizer.decode(generated, skip_special_tokens=True)
        delta = decoded_so_far[len(prev_decoded) :]
        prev_decoded = decoded_so_far

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        yield StreamChunk(
            text=delta,
            token_id=next_id,
            finished=False,
            tokens_generated=len(generated),
            elapsed_s=elapsed,
            ttft_ms=ttft_ms,
            tokens_per_sec=len(generated) / elapsed,
        )

        # Decode next token incrementally using KV cache
        next_x = mx.array([[next_id]], dtype=mx.int32)
        logits = model(next_x, caches=caches)[:, -1, :]
        mx.eval(logits)

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    yield StreamChunk(
        text="",
        token_id=-1,
        finished=True,
        tokens_generated=len(generated),
        elapsed_s=elapsed,
        ttft_ms=ttft_ms,
        tokens_per_sec=len(generated) / elapsed if generated else 0.0,
    )


def chat_complete(
    model: VayuForCausalLM,
    tokenizer: Tokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int = 180,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> tuple[str, dict]:
    """Run non-streaming chat completion and return (reply_text, stats)."""
    prompt = format_chatml_prompt(messages, add_generation_prompt=True)
    chunks: list[str] = []
    last_chunk: StreamChunk | None = None
    for chunk in stream_generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    ):
        if chunk.text:
            chunks.append(chunk.text)
        last_chunk = chunk

    stats = {
        "tokens_generated": last_chunk.tokens_generated if last_chunk else 0,
        "ttft_ms": round(last_chunk.ttft_ms, 2) if last_chunk else 0.0,
        "tokens_per_sec": round(last_chunk.tokens_per_sec, 1) if last_chunk else 0.0,
        "elapsed_s": round(last_chunk.elapsed_s, 3) if last_chunk else 0.0,
    }
    return "".join(chunks).strip(), stats
