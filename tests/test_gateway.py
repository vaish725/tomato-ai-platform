"""Gateway tests against a scripted provider; no real model calls."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from services.gateway import providers
from services.gateway.main import create_app
from shared.config import load_settings

SSE = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'


def fake_provider(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("stream"):
        return httpx.Response(200, content=SSE)
    # Echo what was forwarded so tests can assert on it
    return httpx.Response(200, json={"host": request.url.host, "sent": body})


@pytest.fixture
def client(tmp_path):
    settings = load_settings({
        "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path}/t.db",
        "ENABLE_EVAL_HOOKS": "true",
        "GEMINI_API_KEY": "x", "GROQ_API_KEY": "y",
    })
    app = create_app(settings, httpx.MockTransport(fake_provider))
    with TestClient(app) as c:
        yield c


def chat(client, key=None, **extra):
    key = key or client.post("/api/eval/team").json()["api_key"]
    return client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "x"}],
              **extra})


def test_providers(client):
    listed = client.get("/api/eval/providers").json()
    assert listed == {"providers": ["gemini", "groq"]}


def test_bad_key(client):
    assert chat(client, key="nope").status_code == 401


def test_routing_and_tools(client):
    tools = [{"type": "function", "function": {"name": "f"}}]
    sent = chat(client, tools=tools).json()
    assert sent["host"] == "generativelanguage.googleapis.com"
    assert sent["sent"]["tools"] == tools
    named = chat(client, model="openai/gpt-oss-20b").json()
    assert named["host"] == "api.groq.com"


def test_streaming(client):
    response = chat(client, stream=True)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == SSE


def test_messages_required(client):
    assert chat(client, messages=[]).status_code == 400


def test_circuit_half_open():
    now = [100.0]
    state = providers.Health(1, clock=lambda: now[0])
    for _ in range(providers.FAILURE_THRESHOLD):
        state.failure()
    assert not state.allow()
    now[0] += providers.COOLDOWN
    assert state.allow() and not state.allow()  # exactly one probe
    state.success(1)
    assert state.allow() and not state.open
