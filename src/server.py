"""FastAPI streaming inference server, OpenAI-compatible API, and Edge AI telemetry backend for Vayu-28M."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.generate import stream_generate
from src.model import VayuConfig, VayuForCausalLM, count_parameters, load_vayu_model
from src.tokenizer_utils import format_chatml_prompt, load_tokenizer
from src.train_common import load_json_config

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("VAYU_CONFIG", ROOT_DIR / "configs" / "vayu_28m.json"))
ARTIFACTS_DIR = Path(os.environ.get("VAYU_ARTIFACTS", ROOT_DIR / "artifacts"))
UI_INDEX = ROOT_DIR / "ui" / "index.html"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_tokens: int = Field(default=160, ge=8, le=450)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.08, ge=1.0, le=1.5)
    stream: bool = True


class PrecisionRequest(BaseModel):
    precision: str = Field(pattern="^(bf16|int4)$")


class TokenizeRequest(BaseModel):
    text: str


class ModelRuntime:
    """Thread-safe holder for the active Vayu-28M model (BF16 or INT4) and tokenizer."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cfg = load_json_config(CONFIG_PATH)
        self.tokenizer = None
        self.model: Optional[VayuForCausalLM] = None
        self.precision = "bf16"
        self.weights_size_mb = 0.0
        self.num_params = 0

    def ensure_loaded(self, preferred_precision: str | None = None) -> None:
        with self.lock:
            if self.tokenizer is None:
                tok_path = ARTIFACTS_DIR / "tokenizer.json"
                if not tok_path.exists():
                    raise FileNotFoundError(f"Tokenizer missing at {tok_path}. Run prepare_data.py first.")
                self.tokenizer = load_tokenizer(tok_path)

            if self.model is not None and (preferred_precision is None or preferred_precision == self.precision):
                return

            target = preferred_precision or self.precision
            bf16_path = ARTIFACTS_DIR / "checkpoints" / "sft" / "vayu_28m_sft.safetensors"
            if not bf16_path.exists():
                bf16_path = ARTIFACTS_DIR / "checkpoints" / "sft" / "vayu_28m_sft_latest.safetensors"
            if not bf16_path.exists():
                bf16_path = ARTIFACTS_DIR / "checkpoints" / "pretrain" / "best.safetensors"
            int4_path = ARTIFACTS_DIR / "checkpoints" / "quantized" / "vayu_28m_int4.safetensors"

            if target == "int4" and int4_path.exists():
                q_cfg = self.cfg["quantize"]
                self.model = load_vayu_model(
                    int4_path,
                    config_path=CONFIG_PATH,
                    quantized_bits=q_cfg["bits"],
                    quantized_group_size=q_cfg["group_size"],
                )
                self.precision = "int4"
                self.weights_size_mb = round(int4_path.stat().st_size / (1024 * 1024), 2)
            elif bf16_path.exists():
                self.model = load_vayu_model(bf16_path, config_path=CONFIG_PATH)
                self.precision = "bf16"
                self.weights_size_mb = round(bf16_path.stat().st_size / (1024 * 1024), 2)
            else:
                # Fallback uninitialized model only if no checkpoints exist yet
                self.model = VayuForCausalLM(VayuConfig(**self.cfg["architecture"]))
                mx.eval(self.model.parameters())
                self.precision = "bf16"
                self.weights_size_mb = 0.0

            self.num_params = count_parameters(self.model)
            mx.clear_cache()


runtime = ModelRuntime()
app = FastAPI(title="Vayu-28M Edge AI Server", version="0.1.0")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


@app.get("/")
def serve_ui():
    if not UI_INDEX.exists():
        raise HTTPException(status_code=404, detail="UI file not found")
    return FileResponse(UI_INDEX)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": runtime.cfg["model_name"]}


@app.get("/api/metrics")
def get_metrics():
    """Return active model status, training loss curves, and BF16/INT4 benchmark report."""
    try:
        runtime.ensure_loaded()
        loaded = True
    except FileNotFoundError:
        loaded = False

    report_path = ARTIFACTS_DIR / "metrics" / "benchmark_report.json"
    benchmark = json.loads(report_path.read_text()) if report_path.exists() else None
    pretrain_log = _read_jsonl(ARTIFACTS_DIR / "metrics" / "pretrain_log.jsonl")
    sft_log = _read_jsonl(ARTIFACTS_DIR / "metrics" / "sft_log.jsonl")

    int4_available = (ARTIFACTS_DIR / "checkpoints" / "quantized" / "vayu_28m_int4.safetensors").exists()
    active_mem_mb = round(mx.get_active_memory() / (1024 * 1024), 2)

    return {
        "model_name": runtime.cfg["model_name"],
        "loaded": loaded,
        "precision": runtime.precision,
        "int4_available": int4_available,
        "parameters": runtime.num_params or 27_795_968,
        "weights_size_mb": runtime.weights_size_mb,
        "active_memory_mb": active_mem_mb,
        "architecture": runtime.cfg["architecture"],
        "benchmark": benchmark,
        "pretrain_log": pretrain_log,
        "sft_log": sft_log,
    }


@app.post("/api/switch_precision")
def switch_precision(req: PrecisionRequest):
    if req.precision == "int4" and not (ARTIFACTS_DIR / "checkpoints" / "quantized" / "vayu_28m_int4.safetensors").exists():
        raise HTTPException(status_code=404, detail="4-bit quantized weights not found. Run eval_quantize.py first.")
    runtime.ensure_loaded(preferred_precision=req.precision)
    return {
        "precision": runtime.precision,
        "weights_size_mb": runtime.weights_size_mb,
        "active_memory_mb": round(mx.get_active_memory() / (1024 * 1024), 2),
    }


@app.post("/api/tokenize")
def tokenize_inspector(req: TokenizeRequest):
    runtime.ensure_loaded()
    enc = runtime.tokenizer.encode(req.text)
    tokens = [
        {"id": tid, "piece": runtime.tokenizer.decode([tid], skip_special_tokens=False)}
        for tid in enc.ids
    ]
    return {"count": len(tokens), "tokens": tokens}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    runtime.ensure_loaded()
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    prompt = format_chatml_prompt(msgs, add_generation_prompt=True)

    def event_stream():
        with runtime.lock:
            for chunk in stream_generate(
                runtime.model,
                runtime.tokenizer,
                prompt,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
            ):
                payload = {
                    "text": chunk.text,
                    "finished": chunk.finished,
                    "tokens_generated": chunk.tokens_generated,
                    "ttft_ms": round(chunk.ttft_ms, 1),
                    "tokens_per_sec": round(chunk.tokens_per_sec, 1),
                    "active_memory_mb": round(mx.get_active_memory() / (1024 * 1024), 2),
                    "precision": runtime.precision,
                }
                yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
def openai_chat_completions(req: ChatRequest):
    """OpenAI-compatible local edge endpoint for SDK integration demos."""
    runtime.ensure_loaded()
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    prompt = format_chatml_prompt(msgs, add_generation_prompt=True)
    created = int(time.time())

    if req.stream:
        def sse_openai():
            with runtime.lock:
                for chunk in stream_generate(
                    runtime.model,
                    runtime.tokenizer,
                    prompt,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    repetition_penalty=req.repetition_penalty,
                ):
                    data = {
                        "id": f"vayu-{created}",
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": f"vayu-28m-{runtime.precision}",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk.text} if chunk.text else {},
                                "finish_reason": "stop" if chunk.finished else None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(data)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_openai(), media_type="text/event-stream")

    text_parts = []
    last_toks = 0
    with runtime.lock:
        for chunk in stream_generate(
            runtime.model,
            runtime.tokenizer,
            prompt,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
        ):
            if chunk.text:
                text_parts.append(chunk.text)
            last_toks = chunk.tokens_generated

    return JSONResponse(
        {
            "id": f"vayu-{created}",
            "object": "chat.completion",
            "created": created,
            "model": f"vayu-28m-{runtime.precision}",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(text_parts).strip()},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": last_toks},
        }
    )
