"""Gateway data plane: OpenAI-compatible chat completions."""
import asyncio
import json
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jsonschema.exceptions import SchemaError
from redis.asyncio import from_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.gateway import eval_hooks
from services.gateway.cache import (SemanticCache, cacheable_answer,
                                    cached_completion)
from services.gateway.guardrails import (add_usage_blocks, as_sse,
                                         blocked_topic, output_validator,
                                         redact, redact_body, repair_body, violation)
from services.gateway.limits import (estimate, metered, over_budget,
                                     over_rpm, price)
from services.gateway.providers import (POLICIES, Health, Pooled, call,
                                        chain_for, pick_arm, route)
from shared.config import TRACE_STREAM, Settings, load_settings
from shared.db import (Base, Shadow, ShadowResult, add_usage, hash_key,
                       render_prompt, team_for_key)


def error(status: int, message: str, kind: str) -> JSONResponse:
    # Same error shape as OpenAI, so client SDKs parse it
    return JSONResponse({"error": {"message": message, "type": kind}}, status)


MAX_SHADOWS = 20  # beyond this, comparisons are skipped, never queued


def answer_text(completion: dict) -> str:
    """The reply as text; tool calls are shown by name and arguments."""
    message = (completion.get("choices") or [{}])[0].get("message") or {}
    calls = [f"{c['function']['name']}({c['function']['arguments']})"
             for c in message.get("tool_calls") or []]
    return redact(message.get("content") or " ".join(calls))[:2000]


def create_app(settings: Settings | None = None,
               transport: httpx.AsyncBaseTransport | None = None,
               redis=None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One connection per concurrent stream; SQLite takes no pool size
        pool = ({} if "sqlite" in settings.database_url
                else {"pool_size": 50})
        engine = create_async_engine(settings.database_url, **pool)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
        # One shared client reuses connections and keeps overhead low
        app.state.client = httpx.AsyncClient(
            timeout=httpx.Timeout(20, connect=5),
            transport=transport or Pooled())
        app.state.redis = redis or from_url(settings.redis_url)
        app.state.cache = SemanticCache(
            app.state.redis, app.state.client,
            settings.providers.get("gemini"),
            settings.cache_threshold, settings.cache_ttl)
        yield
        await asyncio.gather(*shadows, return_exceptions=True)
        await asyncio.gather(*publishing)  # do not drop traces on shutdown
        await app.state.client.aclose()
        await app.state.redis.aclose()
        await engine.dispose()

    app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)
    app.state.settings = settings
    # Breaker state lives in this process
    breakers = {n: Health(p.latency) for n, p in settings.providers.items()}
    if settings.eval_hooks:
        app.include_router(eval_hooks.router)

    @app.get("/health")
    async def health():
        circuits = {n: "open" if h.open else "closed"
                    for n, h in breakers.items()}
        return {"status": "ok", "circuits": circuits}

    publishing: set[asyncio.Task] = set()
    app.state.publishing = publishing

    async def publish(trace: dict):
        try:
            await app.state.redis.xadd(TRACE_STREAM, {"data": json.dumps(trace)},
                                       maxlen=100_000, approximate=True)
        except Exception:
            logging.warning("trace %s lost: queue unavailable", trace["id"])

    def emit(trace: dict, started: float):
        """Queue the trace without making the request wait for it."""
        trace["latency_ms"] = (time.perf_counter() - started) * 1000
        task = asyncio.create_task(publish(trace))
        publishing.add(task)
        task.add_done_callback(publishing.discard)

    shadows: set[asyncio.Task] = set()
    app.state.shadows = shadows

    async def mirror(team_id: int, body: dict, live: dict):
        """Ask the team's trial provider too. Runs after the live answer, so
        it cannot slow it, and never touches breakers or team budgets."""
        try:
            async with app.state.sessions() as session:
                trial = await session.get(Shadow, team_id)
            provider = trial and settings.providers.get(trial.provider)
            if (not provider or provider.name == live["provider"]
                    or random.random() * 100 >= trial.percent):
                return
            request = {k: v for k, v in body.items()
                       if k not in ("stream", "stream_options")}
            started, text, cost, ok = time.perf_counter(), "", 0.0, False
            try:
                reply = await call(app.state.client, provider, request)
                if ok := 200 <= reply.status < 300:
                    completion = json.loads(reply.content)
                    text = answer_text(completion)
                    cost = price(completion.get("usage") or estimate(
                        request["messages"], len(reply.content)),
                        provider, settings.usd_inr)[1]
            except (httpx.HTTPError, ValueError):
                ok = False
            async with app.state.sessions() as session:
                session.add(ShadowResult(
                    ts=time.time(), team_id=team_id,
                    live_provider=live["provider"],
                    shadow_provider=provider.name, prompt=live["prompt"],
                    live_text=live["text"], shadow_text=text,
                    live_ms=live["ms"],
                    shadow_ms=(time.perf_counter() - started) * 1000,
                    live_cost_inr=live["cost"], shadow_cost_inr=cost, ok=ok))
                await session.commit()
        except Exception:
            logging.warning("shadow comparison failed", exc_info=True)

    async def authenticate(request: Request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not key:
            return None, None, key
        async with app.state.sessions() as session:
            return *await team_for_key(session, key), key

    @app.get("/v1/cache/stats")
    async def cache_stats(request: Request):
        team, _, _ = await authenticate(request)
        if team is None:
            return error(401, "Invalid API key", "authentication_error")
        return await app.state.cache.stats(team.id)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        started = time.perf_counter()
        team, test, key = await authenticate(request)
        if team is None:
            return error(401, "Invalid API key", "authentication_error")

        trace = {
            "id": uuid.uuid4().hex, "ts": time.time(), "team_id": team.id,
            "route": team.policy, "provider": None, "model": None,
            "status": 500, "prompt_tokens": 0, "completion_tokens": 0,
            "cost_inr": 0.0, "cache": "skip", "fallback": False,
            "stream": False, "prompt": "",
        }
        try:
            response = await complete(request, team, test, key, trace)
        except BaseException:
            emit(trace, started)
            raise

        headers = response.headers
        provider = settings.providers.get(headers.get("x-tomato-provider"))
        if provider:
            trace["provider"], trace["model"] = provider.name, provider.model
        trace["status"] = trace.get("failed") or response.status_code
        trace["fallback"] = headers.get("x-tomato-fallback") == "true"
        trace["cache"] = headers.get("x-tomato-cache", "skip")
        headers["x-tomato-trace"] = trace["id"]
        if label := getattr(request.state, "prompt", None):
            headers["x-tomato-prompt"] = label
        if not isinstance(response, StreamingResponse):
            trace.pop("failed", None)
            headers["x-tomato-cost-inr"] = f"{trace['cost_inr']:.8f}"
            emit(trace, started)
            return response

        body_iterator = response.body_iterator

        async def traced():
            try:
                async for chunk in body_iterator:
                    yield chunk
            finally:
                # Close first so usage is recorded even after a disconnect
                with anyio.CancelScope(shield=True):
                    await body_iterator.aclose()
                trace["status"] = trace.pop("failed", trace["status"])
                emit(trace, started)

        response.body_iterator = traced()
        return response

    async def complete(request: Request, team, test, key: str,
                       trace: dict):
        if await over_rpm(app.state.redis, hash_key(key), team.rpm):
            response = error(429, f"Rate limit of {team.rpm} requests per "
                             "minute exceeded", "rate_limit_exceeded")
            response.headers["retry-after"] = "60"
            return response
        if message := over_budget(team):
            return error(429, message, "budget_exceeded")

        try:
            body = await request.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and "prompt" in body:
            # Registry prompt: prepended as system, or sent alone as user
            try:
                async with app.state.sessions() as session:
                    text, request.state.prompt = await render_prompt(
                        session, body.pop("prompt"))
            except ValueError as exc:
                return error(400, str(exc), "invalid_request_error")
            messages = body.get("messages") or []
            role = "system" if messages else "user"
            body["messages"] = [{"role": role, "content": text}, *messages]
        if not isinstance(body, dict) or not body.get("messages"):
            return error(400, "messages is required", "invalid_request_error")
        # Read before redaction, which would merge users that look like PII.
        # It is only hashed, never stored or forwarded from here
        user = str(body.get("user") or "")
        # Redact first: everything below only ever sees masked text
        body = redact_body(body)
        trace["stream"] = bool(body.get("stream"))
        if body.get("model") in POLICIES:
            trace["route"] = body["model"]
        trace["prompt"] = str(body["messages"][-1].get("content") or "")[:2000]
        if topic := blocked_topic(body["messages"], team.blocked_topics):
            return error(400, f"Topic '{topic}' is blocked for this team",
                         "content_policy_violation")
        try:
            validator = output_validator(body)
        except (ValueError, SchemaError):
            return error(400, "Invalid response_format schema",
                         "invalid_request_error")
        if not settings.providers:
            return error(503, "No provider configured", "api_error")

        chain = chain_for(body.get("model", ""), team.policy,
                          settings.providers, breakers)
        # A/B test: only requests that leave the choice to the gateway
        arm, named = None, {p.model for p in settings.providers.values()}
        if (test and body.get("model") not in named | set(POLICIES)
                and {test.provider_a, test.provider_b}
                <= settings.providers.keys()):
            arm = pick_arm(test.percent_b, user)
            first = test.provider_b if arm == "b" else test.provider_a
            chain = sorted(chain, key=lambda p: p.name != first)
            trace["route"] = f"ab:{arm}"
        # Test header: "fail-provider=<name>"
        chaos = request.headers.get("x-tomato-chaos", "")
        # Chaos tests must reach providers; clients can also opt out
        found = None
        # A cached answer could come from the other group, so tests skip it
        if (not arm and not chaos
                and request.headers.get("x-tomato-cache") != "off"):
            found = await app.state.cache.lookup(team.id, body)
        if found and found.answer is not None:
            hit = cached_completion(found.answer, body.get("model", ""))
            hit_headers = {"x-tomato-cache": "hit"}
            if body.get("stream"):
                options = body.get("stream_options") or {}
                return StreamingResponse(
                    as_sse(hit, bool(options.get("include_usage"))),
                    headers=hit_headers, media_type="text/event-stream")
            return JSONResponse(hit, headers=hit_headers)

        served: dict = {}  # which provider answered, and when it was asked

        async def remember(completion: dict):
            if served and len(shadows) < MAX_SHADOWS:
                task = asyncio.create_task(mirror(team.id, body, {
                    "provider": served["provider"], "prompt": trace["prompt"],
                    "text": answer_text(completion), "cost": trace["cost_inr"],
                    "ms": (time.perf_counter() - served["asked"]) * 1000}))
                shadows.add(task)
                task.add_done_callback(shadows.discard)
            if found and (answer := cacheable_answer(completion)):
                await app.state.cache.store(found, answer)

        async def ask(request_body: dict):
            served.setdefault("asked", time.perf_counter())
            reply = await route(
                app.state.client, chain, request_body, breakers,
                chaos.removeprefix("fail-provider="),
                # Simulated failures trip breakers only on test deployments
                record_chaos=settings.eval_hooks)
            if reply:
                served["provider"] = reply.provider.name
            return reply

        async def record(provider, usage: dict):
            tokens, cost = price(usage, provider, settings.usd_inr)
            prompt = usage.get("prompt_tokens") or 0
            trace["prompt_tokens"] += prompt
            trace["completion_tokens"] += tokens - prompt
            trace["cost_inr"] += cost
            async with app.state.sessions() as session:
                await add_usage(session, team.id, tokens, cost)

        def reply_headers(reply):
            return {"x-tomato-provider": reply.provider.name,
                    "x-tomato-fallback": str(reply.provider != chain[0]).lower(),
                    "x-tomato-cache": "miss" if found else "skip",
                    **({"x-tomato-arm": arm} if arm else {})}

        def passthrough(reply):
            if reply is None:
                return error(503, "All providers are unavailable", "api_error")
            return Response(reply.content, reply.status, reply_headers(reply),
                            media_type="application/json")

        async def structured():
            """Validate JSON output, with one repair retry."""
            # The whole answer is needed to validate, so never stream upstream
            current = {k: v for k, v in body.items()
                       if k not in ("stream", "stream_options")}
            spent: dict = {}
            for attempt in range(2):
                reply = await ask(current)
                if reply is None:
                    return passthrough(reply)
                if 200 <= reply.status < 300:
                    completion = json.loads(reply.content)
                    usage = completion.get("usage") or estimate(
                        current["messages"], len(reply.content))
                    await record(reply.provider, usage)
                    spent = add_usage_blocks(spent, usage)
                    bad = [(c["message"], violation(validator, c["message"]))
                           for c in completion["choices"]]
                    bad = [(msg, why) for msg, why in bad if why]
                    if not bad:
                        break
                    content, problem = bad[0][0].get("content") or "", bad[0][1]
                elif (reply.status == 400
                      and b"json_validate_failed" in reply.content):
                    # Groq checks the schema itself and reports it as a 400
                    failed = json.loads(reply.content).get("error", {})
                    content = failed.get("failed_generation") or ""
                    problem = failed.get("message") or "invalid JSON"
                else:
                    return passthrough(reply)
                current = repair_body(current, content, problem)
            else:
                return error(422, f"Output failed validation: {problem}",
                             "output_validation_failed")

            await remember(completion)
            completion["usage"] = spent
            headers = {**reply_headers(reply),
                       "x-tomato-repaired": str(attempt > 0).lower()}
            if body.get("stream"):
                options = body.get("stream_options") or {}
                return StreamingResponse(
                    as_sse(completion, bool(options.get("include_usage"))),
                    headers=headers, media_type="text/event-stream")
            return JSONResponse(completion, headers=headers)

        if validator:
            return await structured()
        reply = await ask(body)
        if reply is None or reply.upstream is None:
            if reply and 200 <= reply.status < 300:
                content = json.loads(reply.content)
                await record(reply.provider, content.get("usage") or estimate(
                    body["messages"], len(reply.content)))
                await remember(content)
            return passthrough(reply)

        async def relay():
            # Pass SSE bytes through untouched, including tool call deltas
            try:
                yield reply.content
                async for chunk in reply.chunks:
                    yield chunk
            except httpx.HTTPError:
                # Bytes are already out, so no fallback: report in-stream
                breakers[reply.provider.name].failure()
                trace["failed"] = 502
                yield b'data: {"error":{"message":"stream interrupted"}}\n\n'
            finally:
                await reply.upstream.aclose()

        options = body.get("stream_options") or {}
        stream = metered(relay(), bool(options.get("include_usage")),
                         body["messages"],
                         lambda usage: record(reply.provider, usage),
                         remember)
        return StreamingResponse(stream, headers=reply_headers(reply),
                                 media_type="text/event-stream")

    return app
