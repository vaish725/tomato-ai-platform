"""Eval runner: compare prompt versions across models through the gateway."""
import logging
import statistics
import time

import httpx
from sqlalchemy import select, update

from shared.db import Dataset, EvalRun, create_team

log = logging.getLogger("worker")


async def run_case(client: httpx.AsyncClient, url: str, key: str,
                   prompt: str, version: int, model: str, case: dict) -> dict:
    body = {"model": model, "temperature": 0, "prompt": {
        "name": prompt, "version": version,
        "variables": case.get("variables") or {}}}
    if case.get("input"):
        body["messages"] = [{"role": "user", "content": case["input"]}]
    started = time.perf_counter()
    try:
        response = await client.post(
            f"{url}/v1/chat/completions", json=body, timeout=90,
            # Cached answers would fake both latency and cost
            headers={"Authorization": f"Bearer {key}", "x-tomato-cache": "off"})
        response.raise_for_status()
        # A fallback means another model answered, so it cannot be scored
        if response.headers.get("x-tomato-fallback") == "true":
            return {"error": "fell back to another provider"}
        output = response.json()["choices"][0]["message"]["content"] or ""
    except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
        return {"error": str(exc)[:200]}
    return {
        "output": output[:500],
        "passed": case["expected"].strip().lower() in output.lower(),
        "ms": (time.perf_counter() - started) * 1000,
        "cost_inr": float(response.headers.get("x-tomato-cost-inr", 0)),
    }


def summarize(version: int, model: str, cases: list[dict]) -> dict:
    times = [c["ms"] for c in cases if "ms" in c]
    return {
        "version": version, "model": model, "cases": len(cases),
        "errors": sum("error" in c for c in cases),
        "accuracy": sum(c.get("passed", False) for c in cases) / len(cases),
        "p50_ms": statistics.median(times) if times else 0,
        "cost_inr": sum(c.get("cost_inr", 0) for c in cases),
        "details": cases,
    }


async def run_pending(sessions, client: httpx.AsyncClient, url: str) -> bool:
    """Execute the oldest queued run; False when there is none."""
    async with sessions() as session:
        run = await session.scalar(select(EvalRun).where(
            EvalRun.status == "queued").order_by(EvalRun.id).limit(1))
        if not run:
            return False
        # Conditional update so two workers cannot claim the same run
        claimed = await session.execute(update(EvalRun).where(
            EvalRun.id == run.id, EvalRun.status == "queued"
        ).values(status="running"))
        await session.commit()
        if not claimed.rowcount:
            return True
    config, status, results = run.config, "done", []
    try:
        async with sessions() as session:
            cases = (await session.get(Dataset, config["dataset"])).cases
            # Each run gets its own team, so its spend shows separately
            key = await create_team(session, name=f"eval-run-{run.id}")
        for version in config["versions"]:
            for model in config["models"]:
                done = [await run_case(client, url, key, config["prompt"],
                                       version, model, case) for case in cases]
                results.append(summarize(version, model, done))
    except Exception:
        log.exception("eval run %s failed", run.id)
        status = "failed"
    async with sessions() as session:
        await session.execute(update(EvalRun).where(EvalRun.id == run.id)
                              .values(status=status, results=results))
        await session.commit()
    return True
