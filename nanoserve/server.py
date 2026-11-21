"""Model server: one base model, any number of LoRA adapters, continuous batching.

The engine runs in a dedicated thread and steps whenever it has work; HTTP handlers submit
requests to it and await their tokens. The ``model`` field of a request selects the adapter
(or the base model), so one batch can mix adapters.

    python -m nanoserve.server --ckpt checkpoints/arith.pt \
        --adapter sub=adapters/sub_dpo.pt --port 8001 --dtype bf16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from nanoserve import lora
from nanoserve.data import CharTokenizer
from nanoserve.engine import Engine, Request
from nanoserve.model import GPT, load_checkpoint
from nanoserve.quant import quantize_int8

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


class CompletionRequest(BaseModel):
    prompt: str
    model: str | None = None
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_k: int | None = Field(default=None, ge=1)
    stream: bool = False


class EngineWorker:
    """Owns the engine; the only thread that touches the model or the KV cache."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.inbox: queue.Queue[Request] = queue.Queue()
        self.stopping = False
        self.thread = threading.Thread(target=self._loop, name="engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopping = True
        self.thread.join(timeout=5)

    def _loop(self) -> None:
        while not self.stopping:
            try:
                block = not self.engine.has_work()
                req = self.inbox.get(block=block, timeout=0.05 if block else None)
                self._submit(req)
                while True:
                    self._submit(self.inbox.get_nowait())
            except queue.Empty:
                pass
            if self.engine.has_work():
                self.engine.step()

    def _submit(self, req: Request) -> None:
        try:
            self.engine.submit(req)
        except ValueError as e:  # reported to the waiting handler, never kills the loop
            req.error, req.done = str(e), True
            if req.on_token is not None:
                req.on_token(req, -1)


def build_app(
    model: GPT,
    tok: CharTokenizer,
    name: str = "nanoserve",
    slots: int = 32,
    cuda_graph: bool = False,
) -> FastAPI:
    engine = Engine(model, max_slots=slots, cuda_graph=cuda_graph)
    worker = EngineWorker(engine)
    adapters = lora.adapter_names(model)
    reg = CollectorRegistry()
    m_requests = Counter("nanoserve_requests", "Completed requests", ["model"], registry=reg)
    m_tokens = Counter("nanoserve_generated_tokens", "Generated tokens", ["model"], registry=reg)
    m_prompt = Counter("nanoserve_prompt_tokens", "Prompt tokens", ["model"], registry=reg)
    buckets = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
    m_ttft = Histogram("nanoserve_ttft_seconds", "TTFT", registry=reg, buckets=buckets)
    m_lat = Histogram("nanoserve_latency_seconds", "Latency", registry=reg, buckets=buckets)
    g_active = Gauge("nanoserve_active_slots", "Slots in use", registry=reg)
    g_waiting = Gauge("nanoserve_queue_depth", "Requests waiting for a slot", registry=reg)
    g_kv = Gauge("nanoserve_kv_cache_bytes", "KV cache reservation", registry=reg)
    g_active.set_function(lambda: len(engine.active))
    g_waiting.set_function(lambda: len(engine.waiting) + worker.inbox.qsize())
    g_kv.set(engine.cache.nbytes)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title=f"nanoserve model server ({name})", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "name": name, "active": len(engine.active)}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        ids = [name, *adapters]
        return {"object": "list", "data": [{"id": i, "object": "model"} for i in ids]}

    def make_request(body: CompletionRequest) -> tuple[Request, asyncio.Queue[int]]:
        adapter = None if body.model in (None, name) else body.model
        if adapter is not None and adapter not in adapters:
            raise HTTPException(404, f"unknown model {body.model!r}; have {[name, *adapters]}")
        bad = sorted({c for c in body.prompt if c not in tok.stoi})
        if not body.prompt or bad:
            raise HTTPException(400, f"prompt is empty or has characters outside vocab: {bad}")
        if body.max_tokens >= engine.max_len:
            raise HTTPException(400, f"max_tokens must be < {engine.max_len}")
        loop = asyncio.get_running_loop()
        tokens: asyncio.Queue[int] = asyncio.Queue()

        def on_token(req: Request, t: int) -> None:
            loop.call_soon_threadsafe(tokens.put_nowait, t)
            if req.done:
                loop.call_soon_threadsafe(tokens.put_nowait, -1)

        req = Request(
            prompt=tok.encode(body.prompt),
            max_new_tokens=body.max_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            adapter=adapter,
            on_token=on_token,
        )
        return req, tokens

    def finish(req: Request, model_id: str) -> dict[str, Any]:
        m_requests.labels(model_id).inc()
        m_tokens.labels(model_id).inc(len(req.output))
        m_prompt.labels(model_id).inc(len(req.prompt))
        m_ttft.observe(req.ttft)
        m_lat.observe(req.latency)
        return {
            "prompt_tokens": len(req.prompt),
            "completion_tokens": len(req.output),
            "total_tokens": len(req.prompt) + len(req.output),
        }

    @app.post("/v1/completions", response_model=None)
    async def completions(body: CompletionRequest) -> dict[str, Any] | StreamingResponse:
        req, tokens = make_request(body)
        model_id = req.adapter or name
        rid = f"cmpl-{uuid.uuid4().hex[:12]}"
        worker.inbox.put(req)

        if body.stream:

            async def events() -> AsyncIterator[str]:
                while (t := await tokens.get()) != -1:
                    chunk = {"id": rid, "choices": [{"text": tok.decode([t]), "index": 0}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                if req.error:
                    yield f"data: {json.dumps({'error': req.error})}\n\n"
                else:
                    yield f"data: {json.dumps({'id': rid, 'usage': finish(req, model_id)})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        while await tokens.get() != -1:
            pass
        if req.error:
            raise HTTPException(400, req.error)
        return {
            "id": rid,
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_id,
            "backend": name,
            "choices": [{"index": 0, "text": tok.decode(req.output), "finish_reason": "length"}],
            "usage": finish(req, model_id),
            "timing": {"ttft_s": req.ttft, "latency_s": req.latency},
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--adapter", action="append", default=[], help="name=path.pt (repeatable)")
    p.add_argument("--name", default="nanoserve", help="model id of the base model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    p.add_argument("--int8", action="store_true", help="int8 weight-only quantization")
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    model, vocab = load_checkpoint(args.ckpt, args.device)
    model.to(DTYPES[args.dtype])
    if args.int8:
        quantize_int8(model)
    for spec in args.adapter:
        adapter_name, path = spec.split("=", 1)
        lora.load_adapter(model, adapter_name, path)
    model.to(DTYPES[args.dtype])
    app = build_app(model, CharTokenizer(vocab), args.name, args.slots, args.cuda_graph)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
