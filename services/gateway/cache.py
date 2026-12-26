"""Per-team semantic cache in Redis, tuned to prefer a miss over a wrong hit."""
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from operator import mul

import httpx

from shared.config import Provider

EMBED_MODEL = "gemini-embedding-2"
MAX_ENTRIES = 100    # newest answers kept per scope
MAX_CHARS = 8000     # longer prompts are not cached
# Words that flip a meaning while barely moving the embedding
NEGATIONS = re.compile(
    r"\b(?:no|not|never|without|cannot)\b|n't\b"
    r"|(?<![\u0900-\u097F])(?:नहीं|नही|मत|न|बिना)(?![\u0900-\u097F])", re.I)
NUMBERS = re.compile(r"\d+(?:[.,]\d+)*")
PLACEHOLDERS = re.compile(r"\[(?:EMAIL|PAN|PHONE|AADHAAR|NAME)\]")


@dataclass
class Lookup:
    name: str                          # Redis list holding this scope
    text: str
    vector: list[float] | None = None
    answer: str | None = None          # set on a hit


def scope_for(team_id: int, body: dict) -> tuple[str, str] | None:
    """(Redis key, question) when a request is safe to cache, else None."""
    messages = body["messages"]
    text = messages[-1].get("content")
    if (messages[-1].get("role") != "user" or not isinstance(text, str)
            or len(text) > MAX_CHARS or (body.get("n") or 1) > 1
            or body.get("tools") or body.get("functions")):
        return None
    # Redaction makes different customers look identical: never share those
    if PLACEHOLDERS.search(json.dumps(messages)):
        return None
    # Everything that must match exactly; only the question is fuzzy
    exact = {
        "params": {k: v for k, v in body.items() if k not in (
            "messages", "stream", "stream_options", "user", "metadata")},
        "history": messages[:-1],
        "numbers": NUMBERS.findall(text),
        "negations": sorted(w.lower() for w in NEGATIONS.findall(text)),
    }
    digest = hashlib.sha256(
        json.dumps(exact, sort_keys=True).encode()).hexdigest()
    return f"cache:{team_id}:{digest}", text


class SemanticCache:
    def __init__(self, redis, client: httpx.AsyncClient,
                 embedder: Provider | None, threshold: float, ttl: int):
        self.redis, self.client, self.embedder = redis, client, embedder
        self.threshold, self.ttl = threshold, ttl

    async def embed(self, text: str) -> list[float] | None:
        """Unit vector, or None so the cache degrades to exact matching."""
        if not self.embedder:
            return None
        try:
            response = await self.client.post(
                f"{self.embedder.base_url}/embeddings", timeout=2,
                headers={"Authorization": f"Bearer {self.embedder.api_key}"},
                json={"model": EMBED_MODEL, "input": text, "dimensions": 768})
            response.raise_for_status()
            vector = response.json()["data"][0]["embedding"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            return None
        length = math.sqrt(sum(map(mul, vector, vector))) or 1
        return [x / length for x in vector]

    async def lookup(self, team_id: int, body: dict) -> Lookup | None:
        scope = scope_for(team_id, body)
        if not scope:
            return None
        found = Lookup(*scope)
        entries = [json.loads(raw) for raw
                   in await self.redis.lrange(found.name, 0, -1)]
        entries = [e for e in entries if e["expires"] > time.time()]
        # Identical text needs no embedding call
        found.answer = next(
            (e["answer"] for e in entries if e["text"] == found.text), None)
        if found.answer is None:
            found.vector = await self.embed(found.text)
            if found.vector:
                scored = [(sum(map(mul, found.vector, e["vector"])),
                           e["answer"]) for e in entries if e["vector"]]
                score, answer = max(scored, default=(0, None))
                if score >= self.threshold:
                    found.answer = answer
        outcome = "hits" if found.answer is not None else "misses"
        await self.redis.hincrby(f"cachestats:{team_id}", outcome, 1)
        return found

    async def store(self, found: Lookup, answer: str):
        entry = {"text": found.text, "vector": found.vector,
                 "answer": answer, "expires": time.time() + self.ttl}
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.lpush(found.name, json.dumps(entry))
            pipe.ltrim(found.name, 0, MAX_ENTRIES - 1)
            pipe.expire(found.name, self.ttl)
            await pipe.execute()

    async def stats(self, team_id: int) -> dict:
        raw = await self.redis.hgetall(f"cachestats:{team_id}")
        counts = {k.decode(): int(v) for k, v in raw.items()}
        hits, misses = counts.get("hits", 0), counts.get("misses", 0)
        total = hits + misses
        return {"hits": hits, "misses": misses,
                "hit_rate": hits / total if total else 0.0}


def cached_completion(answer: str, model: str) -> dict:
    """OpenAI-shaped reply; zero usage because no provider was called."""
    return {
        "id": f"chatcmpl-cache-{time.time_ns()}", "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": answer}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                  "total_tokens": 0},
    }


def cacheable_answer(completion: dict) -> str | None:
    """Only complete, single, plain-text answers are worth replaying."""
    choices = completion.get("choices") or []
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        return None
    message = choices[0].get("message") or {}
    return None if message.get("tool_calls") else message.get("content") or None
