"""Prepare tokenizer, pretraining binary shards, and SFT chat arrays from Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from src.tokenizer_utils import (
    EOS_TOKEN,
    encode_sft_conversation,
    load_tokenizer,
    special_token_ids,
    train_bpe_tokenizer,
)

VAYU_IDENTITY_CONVOS = [
    [
        {"role": "user", "content": "Who are you?"},
        {
            "role": "assistant",
            "content": "I am Vayu, a compact 28-million parameter Small Language Model built in Apple MLX for fast, private edge AI inference.",
        },
    ],
    [
        {"role": "user", "content": "What is Vayu?"},
        {
            "role": "assistant",
            "content": "Vayu is a lightweight foundational language model with 27.8 million parameters, designed to run locally on laptops, mobile chips, and edge hardware without cloud APIs.",
        },
    ],
    [
        {"role": "user", "content": "Hi! Tell me a bit about yourself."},
        {
            "role": "assistant",
            "content": "Hello! I am Vayu-28M, a small on-device AI assistant trained from scratch using MLX. I specialize in fast offline responses with a tiny memory footprint.",
        },
    ],
    [
        {"role": "user", "content": "Why are small language models useful for edge AI?"},
        {
            "role": "assistant",
            "content": "Small language models use very little RAM and battery, respond quickly without internet connectivity, and keep sensitive user data completely private on the device.",
        },
    ],
    [
        {"role": "user", "content": "How big is your model?"},
        {
            "role": "assistant",
            "content": "I have 27.8 million parameters. In 16-bit bfloat16 precision I take about 56 MB, and when quantized to 4-bit I shrink to roughly 15 MB.",
        },
    ],
]


def iter_pretrain_docs(cosmopedia_limit: int, tinystories_limit: int, seed: int = 42):
    """Stream and interleave Cosmopedia-v2 textbooks with TinyStories."""
    cosmo_stream = load_dataset(
        "HuggingFaceTB/smollm-corpus",
        "cosmopedia-v2",
        split="train",
        streaming=True,
    )
    tiny_stream = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True,
    )

    cosmo_iter = iter(cosmo_stream)
    tiny_iter = iter(tiny_stream)
    rng = random.Random(seed)

    cosmo_count = 0
    tiny_count = 0
    while cosmo_count < cosmopedia_limit or tiny_count < tinystories_limit:
        use_cosmo = (
            cosmo_count < cosmopedia_limit
            and (tiny_count >= tinystories_limit or rng.random() < 0.65)
        )
        if use_cosmo:
            try:
                row = next(cosmo_iter)
                text = (row.get("text") or "").strip()
                cosmo_count += 1
                if len(text) >= 60:
                    yield text
            except StopIteration:
                cosmo_count = cosmopedia_limit
        else:
            try:
                row = next(tiny_iter)
                text = (row.get("text") or "").strip()
                tiny_count += 1
                if len(text) >= 40:
                    yield text
            except StopIteration:
                tiny_count = tinystories_limit


def build_tokenizer(
    tokenizer_path: Path,
    vocab_size: int,
    sample_docs: int,
):
    """Train or load Vayu's 8k BPE tokenizer."""
    if tokenizer_path.exists():
        print(f"[data] Loading existing tokenizer from {tokenizer_path}")
        return load_tokenizer(tokenizer_path)

    print(f"[data] Sampling {sample_docs:,} docs from Hugging Face to train {vocab_size}-token BPE...")
    samples: list[str] = []
    cosmo_n = int(sample_docs * 0.65)
    tiny_n = sample_docs - cosmo_n
    for doc in tqdm(iter_pretrain_docs(cosmo_n, tiny_n, seed=101), total=sample_docs, desc="Tokenizer corpus"):
        samples.append(doc)
        if len(samples) >= sample_docs:
            break

    # Include sample ChatML formatting so special tokens and dialogue markers merge cleanly
    for convo in VAYU_IDENTITY_CONVOS * 10:
        samples.append("\n".join(f"{m['role']}: {m['content']}" for m in convo))

    tok = train_bpe_tokenizer(samples, save_path=tokenizer_path, vocab_size=vocab_size)
    print(f"[data] Saved BPE tokenizer to {tokenizer_path} (vocab={tok.get_vocab_size()})")
    return tok


def prepare_pretrain_shards(
    tokenizer,
    out_dir: Path,
    target_train_tokens: int,
    target_val_tokens: int,
) -> dict:
    """Stream HF text and pack uint16 token shards for Stage 1 pretraining."""
    train_bin = out_dir / "pretrain_train.bin"
    val_bin = out_dir / "pretrain_val.bin"
    if train_bin.exists() and val_bin.exists():
        print(f"[data] Pretrain shards already exist in {out_dir}, skipping.")
        return {
            "train_tokens": train_bin.stat().st_size // 2,
            "val_tokens": val_bin.stat().st_size // 2,
        }

    eos_id = special_token_ids(tokenizer)[EOS_TOKEN]
    total_needed = target_train_tokens + target_val_tokens

    print(f"[data] Streaming & packing {total_needed:,} tokens into uint16 shards...")
    tokens_buf: list[int] = []
    pbar = tqdm(total=total_needed, unit="tok", desc="Tokenizing pretrain")
    doc_stream = iter_pretrain_docs(cosmopedia_limit=200_000, tinystories_limit=250_000, seed=42)

    batch_texts: list[str] = []
    for doc in doc_stream:
        batch_texts.append(doc)
        if len(batch_texts) >= 128:
            encoded = tokenizer.encode_batch(batch_texts)
            added = 0
            for enc in encoded:
                tokens_buf.extend(enc.ids)
                tokens_buf.append(eos_id)
                added += len(enc.ids) + 1
            pbar.update(added)
            batch_texts.clear()
            if len(tokens_buf) >= total_needed:
                break

    if batch_texts and len(tokens_buf) < total_needed:
        for enc in tokenizer.encode_batch(batch_texts):
            tokens_buf.extend(enc.ids)
            tokens_buf.append(eos_id)
            pbar.update(len(enc.ids) + 1)
    pbar.close()

    arr = np.array(tokens_buf[:total_needed], dtype=np.uint16)
    val_arr = arr[:target_val_tokens]
    train_arr = arr[target_val_tokens:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)

    print(f"[data] Wrote {len(train_arr):,} train tokens and {len(val_arr):,} val tokens.")
    return {"train_tokens": int(len(train_arr)), "val_tokens": int(len(val_arr))}


def prepare_sft_dataset(
    tokenizer,
    out_dir: Path,
    max_seq_len: int,
    max_examples: int,
) -> dict:
    """Build padded SFT arrays (input_ids, loss_mask) from Smol-SmolTalk & Everyday-Conversations."""
    sft_train_path = out_dir / "sft_train.npz"
    sft_val_path = out_dir / "sft_val.npz"
    if sft_train_path.exists() and sft_val_path.exists():
        print(f"[data] SFT arrays already exist in {out_dir}, skipping.")
        tr = np.load(sft_train_path)
        va = np.load(sft_val_path)
        return {"sft_train_examples": int(tr["input_ids"].shape[0]), "sft_val_examples": int(va["input_ids"].shape[0])}

    pad_id = special_token_ids(tokenizer)["<|pad|>"]
    encoded_examples: list[tuple[list[int], list[int]]] = []

    print("[data] Loading HuggingFaceTB/everyday-conversations-llama3.1-2k...")
    ev_train = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    for row in ev_train:
        enc = encode_sft_conversation(tokenizer, row["messages"], max_seq_len=max_seq_len)
        if enc is not None:
            encoded_examples.append(enc)

    print(f"[data] Streaming up to {max_examples:,} concise chats from HuggingFaceTB/smol-smoltalk...")
    smol_stream = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    pbar = tqdm(total=max_examples, desc="Encoding SFT")
    for row in smol_stream:
        msgs = row.get("messages") or []
        if not msgs:
            continue
        enc = encode_sft_conversation(tokenizer, msgs, max_seq_len=max_seq_len)
        if enc is not None:
            encoded_examples.append(enc)
            pbar.update(1)
            if len(encoded_examples) >= max_examples:
                break
    pbar.close()

    # Add ~0.5% clean Vayu Edge-AI identity dialogues so the model knows its own name
    for _ in range(25):
        for convo in VAYU_IDENTITY_CONVOS:
            enc = encode_sft_conversation(tokenizer, convo, max_seq_len=max_seq_len)
            if enc is not None:
                encoded_examples.append(enc)

    rng = random.Random(42)
    rng.shuffle(encoded_examples)

    val_size = min(1000, max(100, len(encoded_examples) // 20))
    val_items = encoded_examples[:val_size]
    train_items = encoded_examples[val_size:]

    def to_padded_arrays(items: list[tuple[list[int], list[int]]]):
        n = len(items)
        ids_arr = np.full((n, max_seq_len), pad_id, dtype=np.uint16)
        mask_arr = np.zeros((n, max_seq_len), dtype=np.uint8)
        for i, (tids, lmask) in enumerate(items):
            length = len(tids)
            ids_arr[i, :length] = np.array(tids, dtype=np.uint16)
            mask_arr[i, :length] = np.array(lmask, dtype=np.uint8)
        return ids_arr, mask_arr

    tr_ids, tr_mask = to_padded_arrays(train_items)
    va_ids, va_mask = to_padded_arrays(val_items)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(sft_train_path, input_ids=tr_ids, loss_mask=tr_mask)
    np.savez(sft_val_path, input_ids=va_ids, loss_mask=va_mask)

    print(f"[data] Saved {len(train_items):,} SFT train and {len(val_items):,} SFT val conversations.")
    return {"sft_train_examples": len(train_items), "sft_val_examples": len(val_items)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Vayu-28M tokenizer and datasets from Hugging Face.")
    parser.add_argument("--config", default="configs/vayu_28m.json")
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    art = Path(args.artifacts_dir)
    data_cfg = cfg["data"]
    arch_cfg = cfg["architecture"]

    tokenizer = build_tokenizer(
        tokenizer_path=art / "tokenizer.json",
        vocab_size=arch_cfg["vocab_size"],
        sample_docs=data_cfg["tokenizer_sample_docs"],
    )
    pretrain_stats = prepare_pretrain_shards(
        tokenizer=tokenizer,
        out_dir=art / "data",
        target_train_tokens=data_cfg["pretrain_target_tokens"],
        target_val_tokens=data_cfg["val_tokens"],
    )
    sft_stats = prepare_sft_dataset(
        tokenizer=tokenizer,
        out_dir=art / "data",
        max_seq_len=arch_cfg["max_seq_len"],
        max_examples=data_cfg["sft_max_examples"],
    )
    summary = {**pretrain_stats, **sft_stats}
    (art / "data" / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("[data] Done:", json.dumps(summary), flush=True)
    # Exit cleanly without waiting on background HF streaming HTTP prefetch threads
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
