"""Load test: concurrent streams through the gateway against a fake provider.

Overhead is client time minus the time the fake provider itself took, so it
holds everything the gateway and the network in between added. No real model
is called. Run: python tests/loadtest.py
"""
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

STREAMS = 50          # concurrent requests
ROUNDS = 20           # each stream sends this many, one after another
FIRST_DELAY = 0.2     # seconds before the fake provider's first chunk
CHUNKS, GAP = 20, 0.02
# Real users do not all click at once; JITTER=0 measures lockstep bursts
JITTER = float(os.environ.get("JITTER", "0.5"))
WORKERS = os.environ.get("WORKERS", "1")
FAKE, GATEWAY = "http://127.0.0.1:9100", "http://127.0.0.1:9101"

fake = FastAPI()


def event(data: dict) -> bytes:
    return f"data: {json.dumps(data)}\n\n".encode()


@fake.post("/embeddings")
async def embeddings():
    return {"data": [{"embedding": [1.0] + [0.0] * 767}]}


@fake.post("/chat/completions")
async def completions(request: Request):
    await request.body()
    received = time.perf_counter()

    async def stream():
        await asyncio.sleep(FIRST_DELAY)
        for n in range(CHUNKS):
            # Each chunk says how long the provider has held the request
            held = f"{(time.perf_counter() - received) * 1000:.2f};"
            yield event({"choices": [{"index": 0,
                                      "delta": {"content": held}}]})
            await asyncio.sleep(GAP)
        yield event({"choices": [], "usage": {
            "prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40}})
        yield b"data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


async def one(client: httpx.AsyncClient, key: str, n: int, cache: str):
    """Return (first token overhead, whole stream overhead) in ms."""
    headers = {"Authorization": f"Bearer {key}", "x-tomato-cache": cache}
    body = {"model": "auto", "stream": True, "messages": [{
        "role": "user", "content": f"where is order {n}" + (
            # The cache skips redacted text, so only this run carries PII
            ", call me on 98765 43210" if cache == "off" else "")}]}
    held, arrived, sent = [], [], []

    async def trace(name: str, _):
        # Time from the moment the request is written, so waiting inside the
        # test client is not blamed on the server
        if name.endswith("send_request_headers.started"):
            sent.append(time.perf_counter())
    async with client.stream("POST", "/v1/chat/completions",
                             json=body, headers=headers,
                             extensions={"trace": trace}) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if '"content"' in line:
                arrived.append((time.perf_counter() - sent[0]) * 1000)
                delta = json.loads(line[5:])["choices"][0]["delta"]
                held.append(float(delta["content"].split(";")[0]))
    assert len(held) == CHUNKS, "stream was cut short"
    return arrived[0] - held[0], arrived[-1] - held[-1]


def percentile(values: list[float], q: float) -> float:
    return sorted(values)[max(0, int(-(-len(values) * q // 100)) - 1)]


async def run(cache: str):
    limits = httpx.Limits(max_connections=STREAMS,
                          max_keepalive_connections=STREAMS)
    async with httpx.AsyncClient(base_url=GATEWAY, timeout=60,
                                 limits=limits) as client:
        key = (await client.post("/api/eval/team", json={
            "rpm": 1_000_000, "budget_inr": 1_000_000})).json()["api_key"]

        async def worker(w: int, rounds: int):
            rows = []
            for r in range(rounds):
                await asyncio.sleep(random.uniform(0, JITTER))
                rows.append(await one(client, key, w * 1000 + r, cache))
            return rows
        await asyncio.gather(*(worker(w, 1) for w in range(STREAMS)))  # warm
        started = time.perf_counter()
        done = await asyncio.gather(
            *(worker(w, ROUNDS) for w in range(STREAMS)))
        seconds = time.perf_counter() - started
    samples = [s for rows in done for s in rows]
    print(f"cache {cache}: {len(samples)} streams, {STREAMS} concurrent, "
          f"{len(samples) / seconds:.0f} req/s, 0 errors")
    for name, column in (("first token", 0), ("last token", 1)):
        values = [s[column] for s in samples]
        print(f"  {name} overhead ms: " + ", ".join(
            f"p{q} {percentile(values, q):.1f}" for q in (50, 95, 99)))


def serve(app: str, port: str, env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", *app.split(), "--port", port,
         "--log-level", "warning"], env=env,
        cwd=Path(__file__).parent.parent)


async def main():
    env = {**os.environ, "ENABLE_EVAL_HOOKS": "true",
           "GEMINI_API_KEY": "fake", "GROQ_API_KEY": "fake",
           "GEMINI_BASE_URL": FAKE, "GROQ_BASE_URL": FAKE}
    servers = [
        # Several processes, so the fake provider is never the bottleneck
        serve("tests.loadtest:fake --workers 4", "9100", env),
        serve("services.gateway.main:create_app --factory "
              f"--workers {WORKERS}", "9101", env)]
    try:
        async with httpx.AsyncClient() as client:
            for _ in range(100):
                try:
                    (await client.get(f"{GATEWAY}/health")).raise_for_status()
                    break
                except httpx.HTTPError:
                    await asyncio.sleep(0.2)
        for cache in ("off", "on"):
            await run(cache)
    finally:
        for server in servers:
            server.terminate()


if __name__ == "__main__":
    asyncio.run(main())
