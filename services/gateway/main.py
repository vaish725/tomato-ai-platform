"""Gateway data plane: OpenAI-compatible chat completions."""
import json
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from redis.asyncio import from_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.gateway import eval_hooks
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

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        team = None
        if scheme.lower() == "bearer" and key:
            async with app.state.sessions() as session:
                team = await team_for_key(session, key)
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
        if not settings.providers:
            return error(503, "No provider configured", "api_error")

        chain = chain_for(body.get("model", ""), team.policy,
                          settings.providers, breakers)
        # Test header: "fail-provider=<name>"
        chaos = request.headers.get("x-tomato-chaos", "")
        reply = await route(
            app.state.client, chain, body, breakers,
            chaos.removeprefix("fail-provider="),
            # Simulated failures trip breakers only on test deployments
            record_chaos=settings.eval_hooks)
        if reply is None:
            return error(503, "All providers are unavailable", "api_error")

        headers = {
            "x-tomato-provider": reply.provider.name,
            "x-tomato-fallback": str(reply.provider != chain[0]).lower(),
        }
        async def record(usage: dict):
            tokens, cost = price(usage, reply.provider, settings.usd_inr)
            async with app.state.sessions() as session:
                await add_usage(session, team.id, tokens, cost)

        if reply.upstream is None:
            if 200 <= reply.status < 300:
                content = json.loads(reply.content)
                await record(content.get("usage") or estimate(
                    body["messages"], len(reply.content)))
            return Response(reply.content, reply.status, headers,
                            media_type="application/json")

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
                         body["messages"], record)
        return StreamingResponse(stream, headers=headers,
                                 media_type="text/event-stream")

    return app
