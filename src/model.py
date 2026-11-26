"""Vayu-28M Transformer architecture implemented in pure Apple MLX.

A modern Llama-3 / SmolLM-style decoder-only Transformer designed to be
readable in one sitting while using production edge-AI techniques:
  - Pre-norm RMSNorm (faster and simpler than LayerNorm)
  - Rotary Position Embeddings (RoPE) for relative position awareness
  - Grouped-Query Attention (GQA) to shrink KV-cache RAM on edge devices
  - SwiGLU feed-forward network for stronger capacity per parameter
  - Tied input/output embeddings to save ~4.2M parameters
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass
class VayuConfig:
    """Model hyperparameters for Vayu-28M."""

    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_word_embeddings: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "VayuConfig":
        data = json.loads(Path(path).read_text())
        arch = data.get("architecture", data)
        return cls(**arch)

    def to_dict(self) -> dict:
        return asdict(self)


class KVCache:
    """Stores past Key and Value tensors per layer during autoregressive decoding."""

    def __init__(self) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.values is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset = self.keys.shape[2]
        return self.keys, self.values


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization using MLX's fused fast kernel."""

    def __init__(self, dims: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
    """Grouped-Query Causal Self-Attention with Rotary Position Embeddings (RoPE)."""

    def __init__(self, cfg: VayuConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = self.head_dim ** -0.5
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape

        # Project inputs to Q, K, V and reshape to [B, heads, T, head_dim]
        q = self.q_proj(x).reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply RoPE relative position rotation starting at the cached token offset
        offset = cache.offset if cache is not None else 0
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        # Lower-right causal mask when processing >1 query token; single decode step attends to all past KV
        mask = "causal" if seq_len > 1 else None
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)

        # Merge heads back to [B, T, d_model]
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: VayuConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """One decoder block with pre-norm residual connections."""

    def __init__(self, cfg: VayuConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
    ) -> mx.array:
        x = x + self.attn(self.attn_norm(x), cache=cache)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class VayuForCausalLM(nn.Module):
    """Complete Vayu decoder-only causal language model."""

    def __init__(self, cfg: VayuConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        self.norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply standard Llama/GPT initialization with residual-depth scaling."""
        std = 0.02
        res_std = std / math.sqrt(2.0 * self.config.n_layers)
        self.embed_tokens.weight = mx.random.normal(self.embed_tokens.weight.shape, scale=std)
        for layer in self.layers:
            for proj in (layer.attn.q_proj, layer.attn.k_proj, layer.attn.v_proj):
                proj.weight = mx.random.normal(proj.weight.shape, scale=std)
            layer.attn.o_proj.weight = mx.random.normal(layer.attn.o_proj.weight.shape, scale=res_std)
            for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                proj.weight = mx.random.normal(proj.weight.shape, scale=std)
            layer.mlp.down_proj.weight = mx.random.normal(layer.mlp.down_proj.weight.shape, scale=res_std)
        if self.lm_head is not None:
            self.lm_head.weight = mx.random.normal(self.lm_head.weight.shape, scale=std)

    def __call__(
        self,
        input_ids: mx.array,
        caches: Optional[list[KVCache]] = None,
    ) -> mx.array:
        h = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            layer_cache = caches[i] if caches is not None else None
            h = layer(h, cache=layer_cache)
        h = self.norm(h)
        if self.lm_head is not None:
            return self.lm_head(h)
        return self.embed_tokens.as_linear(h)

    def make_caches(self) -> list[KVCache]:
        return [KVCache() for _ in range(len(self.layers))]


def count_parameters(model: nn.Module) -> int:
    """Count total scalar parameters across all weights in the model."""
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def cast_model_dtype(model: nn.Module, dtype_name: str = "bfloat16") -> nn.Module:
    """Cast floating-point model weights to bfloat16 or float32."""
    dtype = getattr(mx, dtype_name)
    model.set_dtype(dtype)
    return model


def save_checkpoint(
    model: nn.Module,
    out_dir: str | Path,
    filename: str = "model.safetensors",
    extra_meta: Optional[dict] = None,
) -> Path:
    """Save model weights (safetensors) plus config JSON sidecar."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    weights_path = out_path / filename
    model.save_weights(str(weights_path))
    meta = {
        "architecture": model.config.to_dict(),
        "num_parameters": count_parameters(model),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out_path / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return weights_path


def load_vayu_model(
    weights_path: str | Path,
    config_path: str | Path | None = None,
    quantized_bits: int | None = None,
    quantized_group_size: int = 64,
) -> VayuForCausalLM:
    """Instantiate VayuForCausalLM and load safetensors weights (optionally 4-bit quantized)."""
    weights_file = Path(weights_path)
    if config_path is None:
        meta_file = weights_file.parent / "model_meta.json"
        if meta_file.exists():
            config_path = meta_file
        else:
            raise FileNotFoundError(f"Missing model_meta.json next to {weights_file}")

    cfg = VayuConfig.from_json(config_path)
    model = VayuForCausalLM(cfg)
    if quantized_bits is not None:
        nn.quantize(model, group_size=quantized_group_size, bits=quantized_bits)
    model.load_weights(str(weights_file))
    mx.eval(model.parameters())
    return model
