import json

import torch
from conftest import tiny_config
from fastapi.testclient import TestClient

from nanoserve import lora
from nanoserve.data import CharTokenizer
from nanoserve.model import GPT
from nanoserve.server import build_app

VOCAB = "abcdefghijklmnopq"


def _client():
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    lora.add_adapter(model, "style")
    return TestClient(build_app(model, CharTokenizer(VOCAB), name="tiny", slots=4))


def test_completion_and_usage():
    with _client() as c:
        r = c.post("/v1/completions", json={"prompt": "abc", "max_tokens": 5})
        assert r.status_code == 200
        body = r.json()
        assert len(body["choices"][0]["text"]) == 5
        assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
        r2 = c.post("/v1/completions", json={"prompt": "abc", "max_tokens": 5, "model": "style"})
        assert r2.json()["model"] == "style"
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
        assert ids == ["tiny", "style"]
        assert "nanoserve_requests_total" in c.get("/metrics").text


def test_streaming_yields_tokens_then_usage():
    with (
        _client() as c,
        c.stream(
            "POST", "/v1/completions", json={"prompt": "ab", "max_tokens": 4, "stream": True}
        ) as r,
    ):
        events = [line[6:] for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert sum("choices" in ch for ch in chunks) == 4
    assert chunks[-1]["usage"]["completion_tokens"] == 4


def test_validation_errors():
    with _client() as c:
        assert c.post("/v1/completions", json={"prompt": "zz"}).status_code == 400
        assert c.post("/v1/completions", json={"prompt": "a", "model": "x"}).status_code == 404
        r = c.post("/v1/completions", json={"prompt": "a", "max_tokens": 99})
        assert r.status_code == 400
