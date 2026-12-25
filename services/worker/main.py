"""Background jobs: store traces from the Redis stream and run evals."""
import asyncio
import json
import logging

import httpx
from redis.asyncio import from_url
from redis.exceptions import ResponseError
from sqlalchemy import update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.worker.evals import run_pending
from shared.config import TRACE_STREAM, load_settings
from shared.db import Base, EvalRun, Trace

GROUP = "writers"
log = logging.getLogger("worker")


async def ensure_group(redis):
    try:
        await redis.xgroup_create(TRACE_STREAM, GROUP, id="0", mkstream=True)
    except ResponseError:
        pass  # already exists


async def drain(redis, sessions, start: str = ">", block: int | None = None):
    """Store one batch; return how many. start="0" retries unacked entries."""
    reply = await redis.xreadgroup(
        GROUP, "worker", {TRACE_STREAM: start}, count=100, block=block)
    entries = reply[0][1] if reply else []
    if not entries:
        return 0
    async with sessions() as session:
        for entry_id, fields in entries:
            try:
                # merge makes a redelivered trace harmless
                await session.merge(Trace(**json.loads(fields[b"data"])))
            except (KeyError, TypeError, ValueError):
                log.warning("dropping malformed trace %s", entry_id)
        await session.commit()
    # Acknowledge only after the rows are durable
    await redis.xack(TRACE_STREAM, GROUP, *[entry_id for entry_id, _ in entries])
    return len(entries)


async def eval_loop(sessions, url: str):
    restarted = True
    async with httpx.AsyncClient() as client:
        while True:
            try:
                if restarted:  # requeue runs a previous crash left behind
                    async with sessions() as session:
                        await session.execute(update(EvalRun).where(
                            EvalRun.status == "running"
                        ).values(status="queued"))
                        await session.commit()
                    restarted = False
                if not await run_pending(sessions, client, url):
                    await asyncio.sleep(2)
            except Exception:
                log.exception("eval loop failed, retrying")
                await asyncio.sleep(5)


async def main():
    settings = load_settings()
    redis = from_url(settings.redis_url)
    engine = create_async_engine(settings.database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    # Evals are slow, so they run beside trace writing, not inside it
    evals = asyncio.create_task(eval_loop(sessions, settings.gateway_url))
    pending = True
    while True:
        try:
            if pending:
                async with engine.begin() as conn:
                    await conn.run_sync(Base.metadata.create_all)
                await ensure_group(redis)
                while await drain(redis, sessions, start="0"):
                    pass  # finish what a previous run left behind
                pending = False
            await drain(redis, sessions, block=2000)
        except Exception:
            # Database or Redis outage: traces wait in the stream
            log.exception("trace write failed, retrying")
            pending = True
            await asyncio.sleep(2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
