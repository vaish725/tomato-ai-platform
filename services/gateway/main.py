"""Gateway data plane: OpenAI-compatible chat completions."""
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.gateway import eval_hooks
from services.gateway.providers import select_provider, send
from shared.config import Settings, load_settings
from shared.db import Base, team_for_key


def error(status: int, message: str, kind: str) -> JSONResponse:
    # Same error shape as OpenAI, so client SDKs parse it
    return JSONResponse({"error": {"message": message, "type": kind}}, status)


def create_app(settings: Settings | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_async_engine(settings.database_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
        # One shared client reuses connections and keeps overhead low
        app.state.client = httpx.AsyncClient(
            timeout=httpx.Timeout(60, connect=5), transport=transport)
        yield
        await app.state.client.aclose()
        await engine.dispose()

    app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan)
    app.state.settings = settings
    if settings.eval_hooks:
        app.include_router(eval_hooks.router)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        team = None
        if scheme.lower() == "bearer" and key:
            async with app.state.sessions() as session:
                team = await team_for_key(session, key)
        if team is None:
            return error(401, "Invalid API key", "authentication_error")

        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not body.get("messages"):
            return error(400, "messages is required", "invalid_request_error")
        if not settings.providers:
            return error(503, "No provider configured", "api_error")

        provider = select_provider(body.get("model", ""), settings.providers)
        try:
            upstream = await send(app.state.client, provider, body)
            if not (body.get("stream") and upstream.is_success):
                content = await upstream.aread()
                await upstream.aclose()
                return Response(content, upstream.status_code,
                                media_type="application/json")
        except httpx.HTTPError:
            return error(502, f"{provider.name} is unavailable", "api_error")

        async def relay():
            # Pass SSE bytes through untouched, including tool call deltas
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(relay(), media_type="text/event-stream")

    return app
