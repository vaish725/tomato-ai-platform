"""Gateway tests against a scripted provider; no real model calls."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from services.gateway import providers
from services.gateway.main import create_app
from shared.config import load_settings

SSE = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'


GEMINI, GROQ = "generativelanguage.googleapis.com", "api.groq.com"
# host -> status code (or exception) the fake provider should fail with
FAILS: dict = {}
CALLS: list = []


def fake_provider(request: httpx.Request) -> httpx.Response:
    CALLS.append(request.url.host)
    fail = FAILS.get(request.url.host)
    if isinstance(fail, Exception):
        raise fail
    if fail:
        return httpx.Response(fail, json={"error": {}})
    body = json.loads(request.content)
    if body.get("stream"):
        return httpx.Response(200, content=SSE)
    # Echo what was forwarded so tests can assert on it
    return httpx.Response(200, json={"host": request.url.host, "sent": body})


@pytest.fixture
def client(tmp_path, monkeypatch):
    FAILS.clear()
    CALLS.clear()
    monkeypatch.setattr(providers, "BACKOFF", 0)
    settings = load_settings({
        "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path}/t.db",
        "ENABLE_EVAL_HOOKS": "true",
        "GEMINI_API_KEY": "x", "GROQ_API_KEY": "y",
    })
    app = create_app(settings, httpx.MockTransport(fake_provider))
    with TestClient(app) as c:
        yield c


def chat(client, key=None, chaos=None, **extra):
    key = key or client.post("/api/eval/team").json()["api_key"]
    return client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}",
                 **({"X-Tomato-Chaos": f"fail-provider={chaos}"}
                    if chaos else {})},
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
    assert sent["host"] == GROQ  # default policy is fastest
    assert sent["sent"]["tools"] == tools
    assert chat(client, model="quality").json()["host"] == GEMINI
    assert chat(client, model="cheapest").json()["host"] == GROQ
    named = chat(client, model="gemini-flash-lite-latest").json()
    assert named["host"] == GEMINI


def test_streaming(client):
    response = chat(client, stream=True)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == SSE


def test_messages_required(client):
    assert chat(client, messages=[]).status_code == 400


@pytest.mark.parametrize("failure", [429, 500, 401,
                                     httpx.ReadTimeout("slow")])
def test_fallback(client, failure):
    FAILS[GROQ] = failure
    response = chat(client)
    assert response.json()["host"] == GEMINI
    assert response.headers["x-tomato-fallback"] == "true"


def test_client_error_is_not_retried(client):
    FAILS[GROQ] = 400
    assert chat(client).status_code == 400
    assert CALLS == [GROQ]


@pytest.mark.parametrize("stream", [False, True])
def test_chaos(client, stream):
    for name in ("groq", "gemini", "groq"):
        response = chat(client, chaos=name, stream=stream)
        assert response.status_code == 200
        assert response.headers["x-tomato-provider"] != name


def test_everything_down(client):
    FAILS[GROQ] = FAILS[GEMINI] = 500
    assert chat(client).status_code == 500


def test_circuit_stops_calls(client):
    FAILS[GROQ] = 500
    for _ in range(4):
        assert chat(client).status_code == 200
    assert client.get("/health").json()["circuits"]["groq"] == "open"
    assert CALLS.count(GROQ) == providers.FAILURE_THRESHOLD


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


def test_history_crosses_providers():
    settings = load_settings({"GEMINI_API_KEY": "x", "GROQ_API_KEY": "y"})
    gemini, groq = settings.providers["gemini"], settings.providers["groq"]
    body = {"messages": [{"role": "assistant", "tool_calls": [{"id": "1"}]}]}
    signed = providers.adapt(body, gemini)
    assert "extra_content" in signed["messages"][0]["tool_calls"][0]
    plain = providers.adapt(signed, groq)
    assert "extra_content" not in plain["messages"][0]["tool_calls"][0]
