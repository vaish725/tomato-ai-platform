"""Control plane: metrics, traces, prompts, evals (admin token required)."""
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.agent.refund import answer
from shared.config import Settings, load_settings
from shared.db import (Base, Dataset, EvalRun, Order, Prompt, PromptVersion,
                       Team, Trace, create_team, issue_key, seed_orders)

DASHBOARD = Path(__file__).with_name("dashboard.html")
MAX_ROWS = 50_000  # newest rows considered for one metrics query


def percentile(sorted_values: list[float], q: float) -> float:
    """Nearest-rank percentile of an already sorted list."""
    if not sorted_values:
        return 0.0
    rank = max(1, -(-len(sorted_values) * q // 100))
    return sorted_values[int(rank) - 1]


def summarize(traces: list[Trace], names: dict[int, str]) -> dict:
    latencies = sorted(t.latency_ms for t in traces)
    cached = [t for t in traces if t.cache in ("hit", "miss")]
    teams: dict[int, dict] = {}
    for t in traces:
        row = teams.setdefault(t.team_id, {
            "team_id": t.team_id, "team": names.get(t.team_id, "?"),
            "requests": 0, "tokens": 0, "cost_inr": 0.0})
        row["requests"] += 1
        row["tokens"] += t.prompt_tokens + t.completion_tokens
        row["cost_inr"] += t.cost_inr
    total = len(traces) or 1
    return {
        "requests": len(traces),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        # Server-side failures; 4xx rejections are counted separately
        "error_rate": sum(t.status >= 500 for t in traces) / total,
        "rejected": sum(400 <= t.status < 500 for t in traces),
        "fallbacks": sum(t.fallback for t in traces),
        "cache_hit_rate": (sum(t.cache == "hit" for t in cached)
                           / (len(cached) or 1)),
        "cost_inr": sum(t.cost_inr for t in traces),
        "teams": sorted(teams.values(), key=lambda r: -r["cost_inr"]),
    }


class NewVersion(BaseModel):
    template: str = Field(min_length=1)


class Promotion(BaseModel):
    version: int


class Case(BaseModel):
    expected: str = Field(min_length=1)  # must appear in the reply
    input: str = ""
    variables: dict[str, str] = {}


class NewDataset(BaseModel):
    cases: list[Case] = Field(min_length=1, max_length=50)


class NewRun(BaseModel):
    prompt: str
    dataset: str
    versions: list[int] = Field(min_length=1, max_length=5)
    models: list[str] = Field(min_length=1, max_length=5)


class Question(BaseModel):
    customer: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=2000)


def as_dict(row) -> dict:
    return {c.name: getattr(row, c.name) for c in row.__table__.columns}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_async_engine(settings.database_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with app.state.sessions() as session:
            await seed_orders(session)
        app.state.agent_key = None
        async with httpx.AsyncClient() as app.state.http:
            yield
        await engine.dispose()

    app = FastAPI(title="Tomato AI Control Plane", lifespan=lifespan)

    def admin(authorization: str = Header("")):
        token = authorization.removeprefix("Bearer ").encode()
        expected = settings.admin_token.encode()
        # No configured token means no access at all
        if not expected or not secrets.compare_digest(token, expected):
            raise HTTPException(401, "Invalid admin token")

    async def recent(limit: int, since: float = 0):
        async with app.state.sessions() as session:
            query = (select(Trace).where(Trace.ts >= since)
                     .order_by(Trace.ts.desc()).limit(limit))
            traces = list(await session.scalars(query))
            names = dict((await session.execute(
                select(Team.id, Team.name))).all())
        return traces, names

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    async def dashboard():
        return DASHBOARD.read_text()

    @app.get("/api/metrics", dependencies=[Depends(admin)])
    async def metrics(hours: float = Query(24, gt=0, le=720)):
        traces, names = await recent(MAX_ROWS, time.time() - hours * 3600)
        return summarize(traces, names)

    @app.get("/api/traces", dependencies=[Depends(admin)])
    async def traces(limit: int = Query(50, gt=0, le=500)):
        rows, names = await recent(limit)
        return [{**as_dict(t), "team": names.get(t.team_id, "?")}
                for t in rows]

    registry = [Depends(admin)]

    @app.post("/api/prompts/{name}/versions", dependencies=registry)
    async def add_version(name: str, body: NewVersion):
        async with app.state.sessions() as session:
            latest = await session.scalar(select(func.max(
                PromptVersion.version)).where(PromptVersion.name == name))
            version = (latest or 0) + 1
            session.add(PromptVersion(name=name, version=version,
                                      template=body.template))
            if not latest:  # the first version goes live immediately
                session.add(Prompt(name=name, live=version))
            await session.commit()
        return {"name": name, "version": version}

    @app.get("/api/prompts", dependencies=registry)
    async def prompts():
        async with app.state.sessions() as session:
            live = {p.name: p.live for p in
                    await session.scalars(select(Prompt))}
            versions = await session.scalars(select(PromptVersion).order_by(
                PromptVersion.name, PromptVersion.version))
            return [{**as_dict(v), "live": live.get(v.name) == v.version}
                    for v in versions]

    @app.post("/api/prompts/{name}/promote", dependencies=registry)
    async def promote(name: str, body: Promotion):
        async with app.state.sessions() as session:
            if not await session.get(PromptVersion, (name, body.version)):
                raise HTTPException(404, "No such prompt version")
            (await session.get(Prompt, name)).live = body.version
            await session.commit()
        return {"name": name, "live": body.version}

    @app.put("/api/datasets/{name}", dependencies=registry)
    async def put_dataset(name: str, body: NewDataset):
        async with app.state.sessions() as session:
            await session.merge(Dataset(name=name, cases=[
                case.model_dump() for case in body.cases]))
            await session.commit()
        return {"name": name, "cases": len(body.cases)}

    @app.post("/api/evals", dependencies=registry, status_code=202)
    async def start_eval(body: NewRun):
        async with app.state.sessions() as session:
            if not await session.get(Dataset, body.dataset):
                raise HTTPException(404, "No such dataset")
            for version in body.versions:
                if not await session.get(PromptVersion, (body.prompt, version)):
                    raise HTTPException(404, f"No version {version}")
            run = EvalRun(ts=time.time(), status="queued",
                          config=body.model_dump())
            session.add(run)
            await session.commit()
            return {"id": run.id, "status": run.status}

    @app.get("/api/evals", dependencies=registry)
    async def evals(limit: int = Query(20, gt=0, le=100)):
        async with app.state.sessions() as session:
            runs = await session.scalars(
                select(EvalRun).order_by(EvalRun.id.desc()).limit(limit))
            return [as_dict(run) for run in runs]

    async def agent_key() -> str:
        """One gateway team for the agent; a fresh key per process."""
        if not app.state.agent_key:
            async with app.state.sessions() as session:
                team = await session.scalar(select(Team).where(
                    Team.name == "refund-agent").limit(1))
                app.state.agent_key = await (
                    issue_key(session, team) if team else create_team(
                        session, name="refund-agent", rpm=60, budget_inr=50))
        return app.state.agent_key

    @app.get("/api/agent/orders", dependencies=registry)
    async def orders():
        async with app.state.sessions() as session:
            rows = await session.scalars(select(Order).order_by(Order.id))
            return [as_dict(order) for order in rows]

    @app.post("/api/agent/refund", dependencies=registry)
    async def refund_agent(body: Question):
        try:
            return await answer(
                app.state.sessions, app.state.http, settings.gateway_url,
                await agent_key(), body.customer, body.message)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"Gateway call failed: {exc}"[:200])

    return app
