"""Rate limits, budgets and usage accounting."""
import json
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable

import anyio

from shared.config import Provider
from shared.db import Team

WINDOW = 60  # seconds


async def over_rpm(redis, key_hash: str, rpm: int | None) -> bool:
    """Sliding window, so a burst cannot straddle two fixed minutes."""
    if rpm is None:
        return False
    name, member, now = f"rpm:{key_hash}", uuid.uuid4().hex, time.time()
    # MULTI keeps concurrent requests from reading the same count
    async with redis.pipeline(transaction=True) as pipe:
        pipe.zremrangebyscore(name, 0, now - WINDOW)
        pipe.zadd(name, {member: now})
        pipe.zcard(name)
        pipe.expire(name, WINDOW)
        count = (await pipe.execute())[2]
    if count <= rpm:
        return False
    await redis.zrem(name, member)  # rejected calls do not use up the window
    return True


def over_budget(team: Team) -> str | None:
    if team.budget_inr is not None and team.spent_inr >= team.budget_inr:
        return f"INR budget of {team.budget_inr} exhausted"
    if team.token_budget is not None and team.tokens_used >= team.token_budget:
        return f"Token budget of {team.token_budget} exhausted"
    return None


def price(usage: dict, provider: Provider, usd_inr: float):
    """Return (tokens, cost in INR) from a provider usage block."""
    prompt = usage.get("prompt_tokens") or 0
    total = usage.get("total_tokens") or (
        prompt + (usage.get("completion_tokens") or 0))
    # total - prompt also bills reasoning tokens that some providers omit
    usd = (prompt * provider.input_usd
           + (total - prompt) * provider.output_usd) / 1_000_000
    return total, usd * usd_inr


def estimate(messages: list, output_chars: int) -> dict:
    """About 4 characters per token; only used when no usage arrives."""
    return {"prompt_tokens": len(json.dumps(messages)) // 4,
            "total_tokens": (len(json.dumps(messages)) + output_chars) // 4}


async def metered(source: AsyncGenerator, keep_usage: bool, messages: list,
                  record: Callable[[dict], Awaitable],
                  complete: Callable[[dict], Awaitable] | None = None):
    """Relay an SSE stream, recording its usage exactly once."""
    buffer, usage, chars, recorded = b"", None, 0, False
    text, finish, tools = [], None, False

    async def settle():
        nonlocal recorded
        if not recorded:
            recorded = True
            # Shielded so a client disconnect still gets billed
            with anyio.CancelScope(shield=True):
                await record(usage or estimate(messages, chars))

    try:
        async for chunk in source:
            *lines, buffer = (buffer + chunk).split(b"\n")
            out = []
            for line in lines:
                data = line[5:].strip() if line.startswith(b"data:") else b""
                if data == b"[DONE]":
                    await settle()  # before the client sees the end
                    if complete and not tools:
                        await complete({"choices": [{
                            "finish_reason": finish,
                            "message": {"content": "".join(text)}}]})
                elif data:
                    try:
                        event = json.loads(data)
                    except ValueError:
                        event = {}
                    choices = event.get("choices") or []
                    for choice in choices:
                        delta = choice.get("delta") or {}
                        text.append(delta.get("content") or "")
                        finish = choice.get("finish_reason") or finish
                        tools = tools or bool(delta.get("tool_calls"))
                        chars += len(delta.get("content") or "")
                        chars += len(json.dumps(delta.get("tool_calls") or ""))
                    if event.get("usage"):
                        usage = event["usage"]
                        # Hide the usage-only chunk the client did not request
                        if not choices and not keep_usage:
                            continue
                out.append(line + b"\n")
            yield b"".join(out)
        if buffer:
            yield buffer
    finally:
        with anyio.CancelScope(shield=True):
            await source.aclose()
        await settle()
