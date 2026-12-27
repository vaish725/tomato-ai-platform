"""Gateway tests against a scripted provider; no real model calls."""
import asyncio
import json
import time

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient

from services.agent.refund import answer, no_contacts, run_tool
from services.control.main import create_app as control_app
from services.control.main import percentile, similarity
from services.gateway import providers
from services.gateway.cache import scope_for
from services.gateway.guardrails import redact
from services.gateway.limits import price
from services.gateway.main import create_app
from services.worker.evals import run_pending
from services.worker.main import drain, ensure_group
from shared.config import load_settings

SSE = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
USAGE = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
USAGE_EVENT = b'data: {"choices":[],"usage":%s}\n\n' % json.dumps(USAGE).encode()


GEMINI, GROQ = "generativelanguage.googleapis.com", "api.groq.com"
# host -> status code (or exception) the fake provider should fail with
FAILS: dict = {}
CALLS: list = []


# Scripted reply texts for structured output tests, consumed in order
REPLIES: list = []


# Embeddings by text; unknown text gets a vector unlike all of these
VECTORS = {"refund time?": [1, 0, 0], "when is my refund?": [0.99, 0.1, 0],
           "cancel order?": [0, 1, 0]}


def fake_provider(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/embeddings"):
        text = json.loads(request.content)["input"]
        vector = VECTORS.get(text, [0, 0, 1])
        return httpx.Response(200, json={"data": [{"embedding": vector}]})
    CALLS.append(request.url.host)
    fail = FAILS.get(request.url.host)
    if isinstance(fail, Exception):
        raise fail
    if fail:
        return httpx.Response(fail, json={"error": {}})
    body = json.loads(request.content)
    if REPLIES:
        reply = REPLIES.pop(0)  # a dict is a whole message, such as tool calls
        message = reply if isinstance(reply, dict) else {
            "role": "assistant", "content": reply}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        if body.get("stream"):
            delta = {**choice, "delta": choice.pop("message")}
            return httpx.Response(200, content=(
                f"data: {json.dumps({'choices': [delta]})}\n\n"
                "data: [DONE]\n\n"))
        return httpx.Response(200, json={
            "choices": [choice], "usage": USAGE, "sent": body})
    if body.get("stream"):
        done = b"data: [DONE]"
        return httpx.Response(
            200, content=SSE.replace(done, USAGE_EVENT + done))
    # Echo what was forwarded so tests can assert on it
    return httpx.Response(200, json={"host": request.url.host, "sent": body,
                                     "usage": USAGE})


@pytest.fixture
def client(tmp_path, monkeypatch):
    FAILS.clear()
    CALLS.clear()
    REPLIES.clear()
    monkeypatch.setattr(providers, "BACKOFF", 0)
    settings = load_settings({
        "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path}/t.db",
        "ENABLE_EVAL_HOOKS": "true",
        "GEMINI_API_KEY": "x", "GROQ_API_KEY": "y", "ADMIN_TOKEN": "root",
    })
    app = create_app(settings, httpx.MockTransport(fake_provider),
                     FakeAsyncRedis())
    with TestClient(app) as c:
        c.settings = settings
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
    # The usage chunk is hidden unless requested
    assert response.content.replace(b"\n\n\n", b"\n\n") == SSE


def test_stream_usage_on_request(client):
    response = chat(client, stream=True,
                    stream_options={"include_usage": True})
    assert USAGE_EVENT in response.content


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


def new_key(client, **limits):
    return client.post("/api/eval/team", json=limits).json()["api_key"]


def test_rpm(client):
    key = new_key(client, rpm=2)
    codes = [chat(client, key).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert chat(client, key).headers["retry-after"] == "60"
    # The limit is per key
    assert chat(client, new_key(client, rpm=2)).status_code == 200


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("limit", [{"token_budget": 150},
                                   {"budget_inr": 0.001}])
def test_budget(client, limit, stream):
    key = new_key(client, **limit)
    assert chat(client, key, stream=stream).status_code == 200
    blocked = chat(client, key, stream=stream)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["type"] == "budget_exceeded"


def test_failed_calls_are_free(client):
    key = new_key(client, token_budget=1)
    FAILS[GROQ] = 400
    assert chat(client, key).status_code == 400
    FAILS.clear()
    assert chat(client, key).status_code == 200


def test_price():
    groq = load_settings({"GROQ_API_KEY": "y"}).providers["groq"]
    tokens, cost = price(USAGE, groq, 90)
    assert tokens == 150
    assert cost == pytest.approx((100 * 0.075 + 50 * 0.30) * 90 / 1e6)


@pytest.mark.parametrize("text,masked", [
    ("call 9876543210", "call [PHONE]"),
    ("+91 98765-43210.", "[PHONE]."),
    ("mail a.b+1@tomato.co.in now", "mail [EMAIL] now"),
    ("PAN ABCDE1234F", "PAN [PAN]"),
    ("aadhaar 2345 6789 0123", "aadhaar [AADHAAR]"),
    ("order 12345, Rs 4500, call_9876543210", None),
    ("मेरा नंबर ९८७६५ ४३२१० है", "मेरा नंबर [PHONE] है"),
    ("फोन +९१ ९८७६५४३२१०।", "फोन [PHONE]।"),
    ("नंबर9876543210है", "नंबर[PHONE]है"),
    ("आधार २३४५ ६७८९ ०१२३", "आधार [AADHAAR]"),
    ("नौ आठ सात छह पांच चार तीन दो एक शून्य", "[PHONE]"),
    ("मेरा नाम राहुल शर्मा है", "मेरा नाम [NAME] है"),
    ("Mera naam Asha hai", "Mera naam [NAME] hai"),
    ("मेरा नाम क्या है?", None),
    ("मेरा नाम बदल दो।", None),
    ("एक दो तीन समोसे, ऑर्डर १२३४५", None),
])
def test_redact(text, masked):
    assert redact(text) == (masked or text)


def test_pii_never_reaches_provider(client):
    content = [{"type": "text", "text": "I am a@b.com"}]
    sent = chat(client, messages=[{"role": "user", "content": content}])
    assert sent.json()["sent"]["messages"][0]["content"][0]["text"] == (
        "I am [EMAIL]")


def test_blocked_topic(client):
    key = new_key(client, blocked_topics=["politics"])
    say = lambda role, text: chat(
        client, key, messages=[{"role": role, "content": text},
                               {"role": "user", "content": "hello"}])
    blocked = say("user", "Talk Politics")
    assert blocked.status_code == 400
    assert blocked.json()["error"]["type"] == "content_policy_violation"
    assert CALLS == []
    assert say("system", "Never discuss politics").status_code == 200


SCHEMA = {"type": "json_schema", "json_schema": {"name": "r", "schema": {
    "type": "object", "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}}}}}


def test_schema_repair(client):
    REPLIES.extend(["nope", '{"ok": true}'])
    response = chat(client, response_format=SCHEMA)
    assert response.headers["x-tomato-repaired"] == "true"
    assert response.json()["usage"]["total_tokens"] == 300  # both attempts
    assert "rejected" in response.json()["sent"]["messages"][-1]["content"]


def test_schema_gives_up_after_one_retry(client):
    REPLIES.extend(["{}", "{}", '{"ok": true}'])
    response = chat(client, response_format=SCHEMA)
    assert response.status_code == 422 and len(CALLS) == 2


def test_schema_with_stream(client):
    REPLIES.append('{"ok": true}')
    response = chat(client, response_format=SCHEMA, stream=True)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("data: [DONE]\n\n")
    assert '\\"ok\\": true' in response.text


def test_bad_schema(client):
    bad = {"type": "json_schema", "json_schema": {"schema": {"type": 5}}}
    assert chat(client, response_format=bad).status_code == 400


def ask(client, key, text, **extra):
    """One question; returns (cache header, response)."""
    REPLIES[:] = ["answer"]
    response = chat(client, key, messages=[{"role": "user", "content": text}],
                    **extra)
    return response.headers.get("x-tomato-cache"), response


@pytest.mark.parametrize("stream", [False, True])
def test_semantic_hit(client, stream):
    key = new_key(client)
    assert ask(client, key, "refund time?", stream=stream)[0] == "miss"
    outcome, response = ask(client, key, "when is my refund?", stream=stream)
    assert outcome == "hit" and "answer" in response.text
    assert ask(client, key, "cancel order?", stream=stream)[0] == "miss"
    stats = client.get("/v1/cache/stats",
                       headers={"Authorization": f"Bearer {key}"}).json()
    assert stats == {"hits": 1, "misses": 2, "hit_rate": 1 / 3}


def test_cache_is_per_team(client):
    ask(client, new_key(client), "refund time?")
    assert ask(client, new_key(client), "refund time?")[0] == "miss"


@pytest.mark.parametrize("first,second", [
    ("status of order 41", "status of order 42"),
    ("can I cancel", "can I not cancel"),
    ("mail a@b.com", "mail c@d.com"),
])
def test_no_false_hits(client, first, second):
    key = new_key(client)
    ask(client, key, first)
    assert ask(client, key, second)[0] != "hit"


def test_cache_bypass(client):
    key = new_key(client)
    ask(client, key, "refund time?")
    tools = [{"type": "function", "function": {"name": "f"}}]
    assert ask(client, key, "refund time?", tools=tools)[0] == "skip"
    assert ask(client, key, "refund time?", chaos="groq")[0] == "skip"


def test_cache_expires(client, monkeypatch):
    key = new_key(client)
    ask(client, key, "refund time?")
    later = time.time() + 3601
    monkeypatch.setattr(time, "time", lambda: later)
    assert ask(client, key, "refund time?")[0] == "miss"


def store_traces(client):
    """Run the worker once over everything the gateway queued."""
    async def run():
        state = client.app.state
        await asyncio.gather(*state.publishing)
        await ensure_group(state.redis)
        await drain(state.redis, state.sessions)
    client.portal.call(run)


def test_traces_and_metrics(client):
    key = new_key(client)
    REPLIES.append("answer")
    chat(client, key, messages=[{"role": "user", "content": "I am a@b.com"}])
    chat(client, key, stream=True)
    FAILS[GROQ] = FAILS[GEMINI] = 500
    chat(client, key)
    store_traces(client)
    with TestClient(control_app(client.settings)) as control:
        assert control.get("/api/metrics").status_code == 401
        admin = {"Authorization": "Bearer root"}
        metrics = control.get("/api/metrics", headers=admin).json()
        traces = control.get("/api/traces", headers=admin).json()
        assert control.get("/").status_code == 200
    assert metrics["requests"] == 3 and metrics["error_rate"] == 1 / 3
    assert metrics["teams"][0]["tokens"] == 300
    assert metrics["cost_inr"] > 0 and metrics["p95_ms"] >= metrics["p50_ms"]
    assert sorted(t["status"] for t in traces) == [200, 200, 500]
    assert "I am [EMAIL]" in [t["prompt"] for t in traces]
    assert {t["stream"] for t in traces} == {True, False}


def test_queue_outage_does_not_fail_requests(client, monkeypatch):
    async def broken(*args, **kwargs):
        raise ConnectionError
    monkeypatch.setattr(client.app.state.redis, "xadd", broken)
    assert chat(client).status_code == 200


def test_percentile():
    values = [float(n) for n in range(1, 101)]
    assert percentile(values, 50) == 50 and percentile(values, 95) == 95
    assert percentile([], 95) == 0


ADMIN = {"Authorization": "Bearer root"}


def add_version(control, template):
    return control.post("/api/prompts/faq/versions", headers=ADMIN,
                        json={"template": template}).json()["version"]


def test_prompt_versions_and_promotion(client):
    with TestClient(control_app(client.settings)) as control:
        assert add_version(control, "v1 {{city}}") == 1
        assert add_version(control, "v2 {{ city }}") == 2
        ref = {"name": "faq", "variables": {"city": "Pune"}}
        first = chat(client, prompt=ref)
        assert first.headers["x-tomato-prompt"] == "faq@1"
        assert first.json()["sent"]["messages"][0] == {
            "role": "system", "content": "v1 Pune"}
        assert "prompt" not in first.json()["sent"]
        control.post("/api/prompts/faq/promote", headers=ADMIN,
                     json={"version": 2})
        # No restart: the next request picks up the new version
        assert chat(client, prompt=ref).headers["x-tomato-prompt"] == "faq@2"
    assert chat(client, prompt={"name": "faq"}).status_code == 400
    assert chat(client, prompt={"name": "nope"}).status_code == 400


def test_eval_run(client):
    with TestClient(control_app(client.settings)) as control:
        add_version(control, "one")
        add_version(control, "two")
        control.put("/api/datasets/d", headers=ADMIN, json={"cases": [
            {"input": "q", "expected": "yes"}]})
        run = {"prompt": "faq", "dataset": "d", "versions": [1, 2],
               "models": ["gemini-flash-lite-latest", "openai/gpt-oss-20b"]}
        assert control.post("/api/evals", headers=ADMIN,
                            json=run).status_code == 202
        async def work():
            transport = httpx.ASGITransport(app=client.app)
            async with httpx.AsyncClient(transport=transport) as http:
                sessions = client.app.state.sessions
                # The seeded sample run is older, so it runs first
                assert await run_pending(sessions, http, "http://gw")
                REPLIES.extend(["Yes.", "no", "yes", "no"])
                assert await run_pending(sessions, http, "http://gw")
                assert not await run_pending(sessions, http, "http://gw")
        client.portal.call(work)
        done = control.get("/api/evals", headers=ADMIN).json()[0]
    assert done["status"] == "done"
    assert [r["accuracy"] for r in done["results"]] == [1, 0, 1, 0]
    assert all(r["cost_inr"] > 0 and not r["errors"] for r in done["results"])



def test_refund_agent(client):
    call = {"id": "c1", "type": "function", "function": {
        "name": "issue_refund", "arguments": '{"order_id": "ORD-1001"}'}}
    key = client.post("/api/eval/team").json()["api_key"]
    REPLIES.extend([{"role": "assistant", "tool_calls": [call]}, "Refunded."])
    sessions = client.app.state.sessions
    with TestClient(control_app(client.settings)) as control:
        assert control.get("/api/agent/orders").status_code == 401

        async def work():
            transport = httpx.ASGITransport(app=client.app)
            async with httpx.AsyncClient(transport=transport) as http:
                done = await answer(sessions, http, "http://gw", key,
                                    "asha", "refund ORD-1001")
            assert done["reply"] == "Refunded." and len(done["calls"]) == 2
            assert done["steps"][0]["result"]["refund_status"] == "issued"

            async def attempt(order, customer="asha"):
                return await run_tool(sessions, customer, "issue_refund",
                                      {"order_id": order})
            assert "already" in (await attempt("ORD-1001"))["error"]
            assert "no such" in (await attempt("ORD-2002"))["error"]
            assert "in transit" in (await attempt("ORD-1003"))["error"]
            assert "window" in (await attempt("ORD-2001", "ravi"))["error"]
            big = await attempt("ORD-1002")
            assert big["refund_status"] == "pending_review"
        client.portal.call(work)

        def refunds():
            rows = control.get("/api/agent/orders", headers=ADMIN).json()
            return [row["refund"] for row in rows]

        assert refunds() == ["issued", "pending_review", None, None, None]
        reset = control.post("/api/agent/reset", headers=ADMIN)
        assert reset.json() == {"cleared": 2}
        assert control.post("/api/agent/reset").status_code == 401
        client.portal.call(work_again, sessions)


async def work_again(sessions):
    again = await run_tool(sessions, "asha", "issue_refund",
                           {"order_id": "ORD-1001"})
    assert again["refund_status"] == "issued"


def test_admin_teams_and_keys(client):
    with TestClient(control_app(client.settings)) as control:
        assert control.get("/api/teams").status_code == 401

        def save(method, path, **body):
            return control.request(method, path, headers=ADMIN, json=body)
        bad = save("POST", "/api/teams", name="ops", blocked_topics=[" "])
        assert bad.status_code == 422
        key = save("POST", "/api/teams", name="ops").json()["api_key"]
        assert chat(client, key).status_code == 200
        team = control.get("/api/teams", headers=ADMIN).json()[-1]
        url = f"/api/teams/{team['id']}"
        # Settings changes and revocation apply to the very next request
        save("PUT", url, name="ops", budget_inr=0)
        assert chat(client, key).status_code == 429
        save("PUT", url, name="ops")
        second = save("POST", url + "/keys").json()["api_key"]
        save("DELETE", f"/api/keys/{team['keys'][0]}")
        assert chat(client, key).status_code == 401
        assert chat(client, second).status_code == 200
        assert save("PUT", "/api/teams/999", name="x").status_code == 404


def test_playground(client):
    with TestClient(control_app(client.settings)) as control:
        assert control.post("/api/playground",
                            json={"message": "x"}).status_code == 401
        # Point the control service at the in-process gateway
        control.app.state.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=client.app))
        REPLIES.append("Soon.")
        out = control.post("/api/playground", headers=ADMIN, json={
            "message": "call 98765 43210", "cache": False}).json()
    assert out["status"] == 200 and out["reply"] == "Soon."
    assert "98765" not in out["sent"] and out["provider"]
    assert out["policy"] == "fastest" and out["tokens"] == 150


def test_made_up_contacts_are_blocked():
    for bad in ["Call 1\u2011800\u2011555\u20111234", "mail a@b.com", "see www.x.in",
                "+91 98765 43210"]:
        assert no_contacts(bad).startswith("Sorry"), bad
    for fine in ["ORD-1001 refunded Rs 3400.0", "Delivered 30 days ago", None]:
        assert no_contacts(fine) == fine


def test_shadow_traffic(client):
    with TestClient(control_app(client.settings)) as control:
        key = client.post("/api/eval/team").json()["api_key"]
        team = control.get("/api/teams", headers=ADMIN).json()[-1]["id"]
        url = f"/api/teams/{team}/shadow"
        assert control.put(url, headers=ADMIN,
                           json={"provider": "gemini"}).status_code == 200

        async def settle():
            await asyncio.gather(*client.app.state.shadows)

        def send(**extra):
            response = chat(client, key, **extra)
            client.portal.call(settle)
            return response

        def used():
            return control.get("/api/teams",
                               headers=ADMIN).json()[-1]["tokens_used"]

        # Live goes to Groq; Gemini answers on the side and is not billed
        assert send().json()["host"] == GROQ and CALLS == [GROQ, GEMINI]
        assert used() == USAGE["total_tokens"]
        assert send(stream=True).status_code == 200
        FAILS[GEMINI] = 500
        assert send().status_code == 200
        assert client.get("/health").json()["circuits"]["gemini"] == "closed"
        report = control.get("/api/shadow", headers=ADMIN).json()["reports"][0]
        assert report["messages"] == 3 and report["failed"] == 1
        assert report["shadow"]["cost_inr"] > 0
        control.put(url, headers=ADMIN, json={"provider": ""})
        CALLS.clear()
        send()
        assert CALLS == [GROQ]


def test_similarity():
    assert similarity("Yes, we do.", "yes we do") == 1
    assert similarity("a b", "c d") == 0


def test_mcp_server(client):
    key = new_key(client)
    chat(client, key)
    chat(client, key, messages=[])
    store_traces(client)
    with TestClient(control_app(client.settings)) as control:
        def rpc(method, **params):
            return control.post("/mcp", headers=ADMIN, json={
                "jsonrpc": "2.0", "id": 1, "method": method, "params": params})

        def tool(name, **arguments):
            result = rpc("tools/call", name=name, arguments=arguments).json()
            return result["result"]

        def data(name, **arguments):
            return json.loads(tool(name, **arguments)["content"][0]["text"])

        assert control.post("/mcp", json={}).status_code == 401
        hello = rpc("initialize", protocolVersion="2025-03-26").json()
        assert hello["result"]["protocolVersion"] == "2025-03-26"
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        assert control.post("/mcp", headers=ADMIN,
                            json=note).status_code == 202
        assert len(rpc("tools/list").json()["result"]["tools"]) == 4
        assert data("team_spend", day="today")["teams"][0]["requests"] == 2
        assert data("team_spend")["teams"] == []  # nothing yesterday
        assert data("platform_health")["requests"] == 2
        assert data("recent_failures")[0]["status"] == 400
        assert data("team_budgets")[0]["spent_inr"] > 0
        assert tool("team_spend", day="2026-01-01")["isError"]
        assert data("team_spend", date="2026-01-01")["date"] == "2026-01-01"
        assert tool("team_budgets", extra=1)["isError"]
        assert rpc("tools/call", name="drop").json()["error"]["code"] == -32602
        assert rpc("nope").json()["error"]["code"] == -32601


@pytest.mark.parametrize("first,second", [
    ("मेरा नाम आशा है", "मेरा नाम रवि है"),  # both become [NAME]
    ("रिफंड हुआ है", "रिफंड नहीं हुआ है"),
])
def test_cache_keeps_hindi_requests_apart(first, second):
    keys = [scope_for(1, {"messages": [{"role": "user", "content": redact(t)}]})
            for t in (first, second)]
    assert keys[1] is None or keys[0][0] != keys[1][0]


def test_split_routing(client):
    with TestClient(control_app(client.settings)) as control:
        key = new_key(client)
        team = control.get("/api/teams", headers=ADMIN).json()[-1]["id"]

        def put(**body):
            return control.put(f"/api/teams/{team}/split", headers=ADMIN,
                               json=body)

        assert put(provider_a="groq", provider_b="groq").status_code == 400
        assert put(provider_a="gemini", provider_b="groq").status_code == 200
        seen = {}
        for n in range(20):
            reply = chat(client, key, user=f"user{n}@x.com")
            seen[reply.headers["x-tomato-arm"]] = reply.json()["host"]
        assert seen == {"a": GEMINI, "b": GROQ}
        # Same user, same group; a named model is left out of the test
        arms = {chat(client, key, user="u1").headers["x-tomato-arm"]
                for _ in range(5)}
        assert len(arms) == 1
        named = chat(client, key, model="gemini-flash-lite-latest")
        assert "x-tomato-arm" not in named.headers
        store_traces(client)
        report = control.get("/api/split", headers=ADMIN).json()[0]
        assert report["a"]["requests"] + report["b"]["requests"] == 25
        assert report["a"]["cost_inr"] > report["b"]["cost_inr"] > 0
        put(provider_a="")
        assert "x-tomato-arm" not in chat(client, key).headers
        assert control.get("/api/split", headers=ADMIN).json() == []
