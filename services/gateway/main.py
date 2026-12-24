"""Gateway data plane: OpenAI-compatible chat completions."""
import json
from contextlib import asynccontextmanager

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
                                         redact_body, repair_body, violation)
from services.gateway.limits import (estimate, metered, over_budget,
                                     over_rpm, price)
from services.gateway.providers import Health, chain_for, route
from shared.config import Settings, load_settings
from shared.db import Base, add_usage, hash_key, team_for_key


def error(status: int, message: str, kind: str) -> JSONResponse:
    # Same error shape as OpenAI, so client SDKs parse it
    return JSONResponse({"error": {"message": message, "type": kind}}, status)


def create_app(settings: Settings | None = None,
               transport: httpx.AsyncBaseTransport | None = None,
               redis=None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_async_engine(settings.database_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
        # One shared client reuses connections and keeps overhead low
        app.state.client = httpx.AsyncClient(
            timeout=httpx.Timeout(20, connect=5), transport=transport)
        app.state.redis = redis or from_url(settings.redis_url)
        app.state.cache = SemanticCache(
            app.state.redis, app.state.client,
            settings.providers.get("gemini"),
            settings.cache_threshold, settings.cache_ttl)
        yield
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

    async def authenticate(request: Request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not key:
            return None, key
        async with app.state.sessions() as session:
            return await team_for_key(session, key), key

    @app.get("/v1/cache/stats")
    async def cache_stats(request: Request):
        team, _ = await authenticate(request)
        if team is None:
            return error(401, "Invalid API key", "authentication_error")
        return await app.state.cache.stats(team.id)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        team, key = await authenticate(request)
        if team is None:
            return error(401, "Invalid API key", "authentication_error")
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
        if not isinstance(body, dict) or not body.get("messages"):
            return error(400, "messages is required", "invalid_request_error")
        # Redact first: everything below only ever sees masked text
        body = redact_body(body)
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
        # Test header: "fail-provider=<name>"
        chaos = request.headers.get("x-tomato-chaos", "")
        # Chaos tests must reach providers; clients can also opt out
        found = None
        if not chaos and request.headers.get("x-tomato-cache") != "off":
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

        async def remember(completion: dict):
            if found and (answer := cacheable_answer(completion)):
                await app.state.cache.store(found, answer)

        async def ask(request_body: dict):
            return await route(
                app.state.client, chain, request_body, breakers,
                chaos.removeprefix("fail-provider="),
                # Simulated failures trip breakers only on test deployments
                record_chaos=settings.eval_hooks)

        async def record(provider, usage: dict):
            tokens, cost = price(usage, provider, settings.usd_inr)
            async with app.state.sessions() as session:
                await add_usage(session, team.id, tokens, cost)

        def reply_headers(reply):
            return {"x-tomato-provider": reply.provider.name,
                    "x-tomato-fallback": str(reply.provider != chain[0]).lower(),
                    "x-tomato-cache": "miss" if found else "skip"}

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
