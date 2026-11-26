"""Unit and integration smoke tests for Vayu-28M (runs locally & in GitHub Actions CI)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from fastapi.testclient import TestClient

from src.generate import stream_generate
from src.model import VayuConfig, VayuForCausalLM, count_parameters
from src.tokenizer_utils import encode_sft_conversation, train_bpe_tokenizer
from src.train_sft import masked_cross_entropy


def test_vayu_28m_exact_parameter_count():
    cfg = VayuConfig.from_json(Path("configs/vayu_28m.json"))
    model = VayuForCausalLM(cfg)
    assert count_parameters(model) == 27_795_968


def test_forward_and_kv_cache_equivalence():
    cfg = VayuConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
    )
    model = VayuForCausalLM(cfg)
    prompt = mx.array([[1, 5, 9, 12, 3]], dtype=mx.int32)

    full_logits = model(prompt)
    mx.eval(full_logits)
    assert full_logits.shape == (1, 5, 256)

    # Incremental KV-cache decode should match full parallel logits on last token
    caches = model.make_caches()
    prefill = model(prompt[:, :-1], caches=caches)
    last_cached = model(prompt[:, -1:], caches=caches)
    mx.eval(prefill, last_cached)

    max_diff = float(mx.max(mx.abs(full_logits[:, -1:, :] - last_cached)).item())
    # Metal GPU fused SDPA (T>1) vs single-step decode (T=1) differs slightly in fp32 reduction order (~4e-4)
    tol = 1e-5 if mx.default_device() == mx.cpu else 1e-3
    assert max_diff < tol, f"KV cache divergence too large: {max_diff}"


def test_bpe_tokenizer_and_assistant_loss_mask(tmp_path: Path):
    corpus = [
        "Edge AI runs models directly on local hardware for speed and privacy.",
        "Hello! I am Vayu, a compact small language model built in MLX.",
    ] * 10
    tok_path = tmp_path / "tok.json"
    tok = train_bpe_tokenizer(corpus, tok_path, vocab_size=512)

    # Special tokens must encode cleanly as single token IDs
    assert len(tok.encode("<|im_start|>").ids) == 1
    assert len(tok.encode("<|im_end|>").ids) == 1

    msgs = [
        {"role": "user", "content": "Hello Vayu!"},
        {"role": "assistant", "content": "Hi there! Edge AI is fast."},
    ]
    encoded = encode_sft_conversation(tok, msgs, max_seq_len=64)
    assert encoded is not None
    ids, mask = encoded
    assert len(ids) == len(mask)
    # Prompt tokens must be masked out (0) and assistant reply tokens must be unmasked (1)
    assert mask[0] == 0
    assert sum(mask) > 0
    assert mask[-1] == 1

    # Verify masked_cross_entropy ignores masked tokens cleanly
    cfg = VayuConfig(vocab_size=512, d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=128, max_seq_len=64)
    model = VayuForCausalLM(cfg)
    x = mx.array([ids[:-1]], dtype=mx.int32)
    y = mx.array([ids[1:]], dtype=mx.int32)
    ym = mx.array([mask[1:]], dtype=mx.float32)
    loss = masked_cross_entropy(model, x, y, ym)
    mx.eval(loss)
    assert np.isfinite(float(loss.item()))


def test_4bit_quantization_and_streaming(tmp_path: Path):
    corpus = ["Small language models run locally in 4-bit precision."] * 15
    tok = train_bpe_tokenizer(corpus, tmp_path / "tok.json", vocab_size=512)
    cfg = VayuConfig(vocab_size=512, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=64)
    model = VayuForCausalLM(cfg)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())

    chunks = list(stream_generate(model, tok, "Small language", max_new_tokens=6, temperature=0.0))
    assert chunks[-1].finished is True
    assert chunks[-1].tokens_generated > 0


def test_fastapi_endpoints_smoke(tmp_path: Path, monkeypatch):
    from src import server

    corpus = ["Vayu edge AI model test sentence."] * 10
    tok_path = tmp_path / "tokenizer.json"
    train_bpe_tokenizer(corpus, tok_path, vocab_size=512)

    monkeypatch.setattr(server, "ARTIFACTS_DIR", tmp_path)
    server.runtime.tokenizer = None
    server.runtime.model = None

    client = TestClient(server.app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    tok_resp = client.post("/api/tokenize", json={"text": "Vayu edge AI"})
    assert tok_resp.status_code == 200
    assert tok_resp.json()["count"] > 0


def test_compiled_training_step_reduces_loss():
    import mlx.optimizers as optim
    from src.train_common import make_compiled_step

    cfg = VayuConfig(vocab_size=128, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32)
    model = VayuForCausalLM(cfg)
    opt = optim.AdamW(learning_rate=3e-3)

    def loss_fn(m, x, y):
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    step_fn, state = make_compiled_step(model, opt, loss_fn, grad_clip=1.0)
    x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    y = mx.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=mx.int32)

    losses = []
    for _ in range(8):
        loss, gn = step_fn(x, y)
        mx.eval(loss, gn, state)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected loss to decrease: {losses[0]} -> {losses[-1]}"
