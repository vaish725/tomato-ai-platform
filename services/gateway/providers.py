"""Routing policies, fallback and circuit breaker (providers speak OpenAI)."""
import asyncio
import hashlib
import itertools
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from shared.config import Provider

POLICIES = ("cheapest", "fastest", "quality")
ATTEMPTS = 2            # tries per provider before falling back
BACKOFF = 0.2           # seconds, doubled per retry, plus jitter
MAX_RETRY_AFTER = 2     # a longer wait means fall back immediately
FAILURE_THRESHOLD = 5   # consecutive failures that open the circuit
COOLDOWN = 30           # seconds open before one probe is allowed
# Provider-side config errors (bad key, missing model): fall back, no retry
SKIP = {401, 403, 404}


POOLS = 8


class Pooled(httpx.AsyncBaseTransport):
    """Several small connection pools used in turn.

    httpx rescans its whole pool on every request, so one large pool costs
    CPU that grows with the square of the concurrency."""

    def __init__(self):
        # The default keeps 20 idle connections in total, so this keeps the
        # same order of magnitude warm and avoids new handshakes
        self.pools = [httpx.AsyncHTTPTransport(limits=httpx.Limits(
            max_connections=64, max_keepalive_connections=16))
            for _ in range(POOLS)]
        self.turn = itertools.cycle(self.pools)

    async def handle_async_request(self, request):
        return await next(self.turn).handle_async_request(request)

    async def aclose(self):
        for pool in self.pools:
            await pool.aclose()


class Health:
    """Circuit breaker and observed latency for one provider.

    Closed until FAILURE_THRESHOLD consecutive failures, then open. After
    COOLDOWN one probe passes (half-open): success closes, failure reopens.
    """

    def __init__(self, latency: float, clock=time.monotonic):
        self.latency, self.clock = latency, clock
        self.failures, self.opened_at = 0, 0.0

    @property
    def open(self) -> bool:
        return self.failures >= FAILURE_THRESHOLD

    def allow(self) -> bool:
        if not self.open:
            return True
        if self.clock() - self.opened_at < COOLDOWN:
            return False
        self.opened_at = self.clock()  # only one probe per cooldown
        return True

    def success(self, seconds: float):
        self.failures = 0
        # Moving average drives the "fastest" policy
        self.latency = 0.8 * self.latency + 0.2 * seconds

    def failure(self):
        self.failures += 1
        if self.open:
            self.opened_at = self.clock()


@dataclass
class Reply:
    provider: Provider
    status: int
    content: bytes = b""
    retry_after: float = 0
    # Set only for successful streams
    upstream: httpx.Response | None = None
    chunks: AsyncIterator[bytes] | None = None


def chain_for(model: str, policy: str, providers: dict[str, Provider],
              health: dict[str, Health]) -> list[Provider]:
    """Providers in the order to try them."""
    if model in POLICIES:
        policy = model
    keys = {
        "cheapest": lambda p: p.input_usd + p.output_usd,
        "fastest": lambda p: health[p.name].latency,
        "quality": lambda p: p.quality_rank,
    }
    chain = sorted(providers.values(), key=keys.get(policy, keys["fastest"]))
    # A named model goes to its owner first; the rest remain as fallbacks
    return sorted(chain, key=lambda p: p.model != model)


def pick_arm(percent_b: int, user: str | None) -> str:
    """"a" or "b". The same user always lands in the same group."""
    bucket = (int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) % 100
              if user else random.randrange(100))
    return "b" if bucket < percent_b else "a"


def adapt(body: dict, provider: Provider) -> dict:
    """Make chat history from one provider acceptable to another."""
    messages = []
    for message in body["messages"]:
        message = {k: v for k, v in message.items() if k != "reasoning"}
        calls = []
        for call in message.get("tool_calls") or []:
            if provider.name != "gemini":
                call = {k: v for k, v in call.items() if k != "extra_content"}
            elif "extra_content" not in call:
                # Documented placeholder for calls Gemini did not generate
                call = {**call, "extra_content": {"google": {
                    "thought_signature": "skip_thought_signature_validator"}}}
            calls.append(call)
        if calls:
            message["tool_calls"] = calls
        if provider.name != "gemini":
            message.pop("extra_content", None)
        messages.append(message)
    body = {**body, "model": provider.model, "messages": messages}
    if body.get("stream"):
        # Streams report token counts only when asked
        body["stream_options"] = {**(body.get("stream_options") or {}),
                                  "include_usage": True}
    return body


async def call(client: httpx.AsyncClient, provider: Provider,
               body: dict) -> Reply:
    request = client.build_request(
        "POST", f"{provider.base_url}/chat/completions",
        json=adapt(body, provider),
        headers={"Authorization": f"Bearer {provider.api_key}"},
    )
    upstream = await client.send(request, stream=True)
    try:
        if body.get("stream") and upstream.is_success:
            # Wait for the first chunk so a dead stream can still fall back
            chunks = upstream.aiter_bytes()
            first = await anext(chunks, b"")
            if not first:
                raise httpx.RemoteProtocolError("empty stream")
            return Reply(provider, upstream.status_code, first,
                         upstream=upstream, chunks=chunks)
        content = await upstream.aread()
        await upstream.aclose()
    except BaseException:
        await upstream.aclose()
        raise
    wait = upstream.headers.get("retry-after", "")
    return Reply(provider, upstream.status_code, content,
                 float(wait) if wait.isdigit() else 0)


async def route(client: httpx.AsyncClient, chain: list[Provider], body: dict,
                health: dict[str, Health], chaos: str = "",
                record_chaos: bool = False) -> Reply | None:
    """Try providers in order; return a good reply or the last error."""
    last, attempted = None, False
    # Second pass ignores open circuits, so we never refuse without trying
    for forced in (False, True):
        for provider in chain:
            state = health[provider.name]
            if not forced and not state.allow():
                continue
            attempted = True
            for attempt in range(ATTEMPTS):
                started = time.monotonic()
                simulated = provider.name == chaos
                try:
                    reply = (Reply(provider, 503) if simulated
                             else await call(client, provider, body))
                except httpx.HTTPError:
                    reply = None  # timeout or connection error
                status = reply.status if reply else 0
                if status and status < 500 and status not in SKIP | {429}:
                    state.success(time.monotonic() - started)
                    return reply
                last = reply if reply and not simulated else last
                if not simulated or record_chaos:
                    state.failure()
                if (status in SKIP or state.open or attempt == ATTEMPTS - 1
                        or (reply and reply.retry_after > MAX_RETRY_AFTER)):
                    break
                await asyncio.sleep(
                    BACKOFF * 2 ** attempt + random.uniform(0, BACKOFF))
        if attempted:
            break
    return last
