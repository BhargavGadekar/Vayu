"""BPE tokenizer training, loading, and ChatML formatting helpers for Vayu-28M."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def train_bpe_tokenizer(
    texts: Iterable[str],
    save_path: str | Path,
    vocab_size: int = 8192,
) -> Tokenizer:
    """Train a compact Byte-Level BPE tokenizer from an iterator of raw strings."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a saved Hugging Face tokenizers JSON file."""
    return Tokenizer.from_file(str(path))


def special_token_ids(tokenizer: Tokenizer) -> dict[str, int]:
    """Return integer IDs for Vayu's core special tokens."""
    return {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}


def format_chatml_prompt(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Render a conversation list into ChatML prompt text."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"].strip()
        content = msg["content"].strip()
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def encode_sft_conversation(
    tokenizer: Tokenizer,
    messages: list[dict[str, str]],
    max_seq_len: int = 512,
) -> tuple[list[int], list[int]] | None:
    """Encode a multi-turn ChatML conversation with an assistant-only loss mask.

    Returns (token_ids, loss_mask) where loss_mask[i] == 1 ONLY on tokens
    inside assistant turns (including the closing `<|im_end|>`), so the model
    is trained strictly on assistant responses and learns when to stop.
    Returns None if the conversation has no valid assistant tokens within max_seq_len.
    """
    token_ids: list[int] = []
    loss_mask: list[int] = []

    for msg in messages:
        role = msg.get("role", "").strip().lower()
        content = msg.get("content", "").strip()
        if not role or not content:
            continue
        if role not in ("system", "user", "assistant"):
            continue

        header_ids = tokenizer.encode(f"{IM_START}{role}\n").ids
        body_ids = tokenizer.encode(f"{content}{IM_END}\n").ids

        if len(token_ids) + len(header_ids) + len(body_ids) > max_seq_len:
            break

        token_ids.extend(header_ids)
        loss_mask.extend([0] * len(header_ids))

        token_ids.extend(body_ids)
        if role == "assistant":
            loss_mask.extend([1] * len(body_ids))
        else:
            loss_mask.extend([0] * len(body_ids))

    if len(token_ids) < 8 or sum(loss_mask) < 4:
        return None
    return token_ids, loss_mask
