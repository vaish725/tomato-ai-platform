"""Control plane: metrics, traces and the dashboard (admin token required)."""
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from shared.config import Settings, load_settings
from shared.db import Base, Team, Trace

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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_async_engine(settings.database_url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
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
        return [{**{c.name: getattr(t, c.name) for c in Trace.__table__.columns},
                 "team": names.get(t.team_id, "?")} for t in rows]

    return app
