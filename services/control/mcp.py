"""MCP server over the platform: read-only tools for an AI assistant.

Streamable HTTP with plain JSON replies, so no session or event stream."""
import json
import time
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, select

from shared.db import Team, Trace

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")  # newest first
IST = timezone(timedelta(hours=5, minutes=30))  # costs are in INR


def schema(**properties) -> dict:
    return {"type": "object", "properties": properties}


TOOLS = [
    {"name": "team_spend",
     "description": "AI spend per team on one day (IST), highest first. "
                    "Answers which team spent the most.",
     "inputSchema": schema(
         day={"type": "string", "enum": ["today", "yesterday"],
              "description": "Default yesterday. The server knows the date."},
         date={"type": "string", "description":
               "YYYY-MM-DD, only for a date the user typed. Replaces day."})},
    {"name": "platform_health",
     "description": "Requests, latency, errors, fallbacks, cache hit rate "
                    "and cost over the last hours.",
     "inputSchema": schema(hours={"type": "number", "description": "1-720"})},
    {"name": "team_budgets",
     "description": "Each team's total spend against its spending limit.",
     "inputSchema": schema()},
    {"name": "recent_failures",
     "description": "Latest requests that were rejected or failed.",
     "inputSchema": schema(limit={"type": "integer", "description": "1-50"})},
]


def day_bounds(day: str, named: str | None,
               now: datetime) -> tuple[date, float, float]:
    """The IST date and its start and end as timestamps."""
    if named:
        wanted = date.fromisoformat(named)
    elif day in ("today", "yesterday"):
        wanted = now.date() - timedelta(days=day == "yesterday")
    else:  # assistants guess the date from the user's own timezone
        raise ValueError('day must be "today" or "yesterday"')
    start = datetime.combine(wanted, datetime.min.time(), IST).timestamp()
    return wanted, start, start + 86400


async def team_spend(session, day: str = "yesterday",
                     date: str | None = None) -> dict:
    wanted, start, end = day_bounds(day, date, datetime.now(IST))
    cost = func.sum(Trace.cost_inr)
    rows = await session.execute(
        select(Team.name, func.count(), cost).join(Team, Team.id == Trace.team_id)
        .where(Trace.ts >= start, Trace.ts < end)
        .group_by(Team.id, Team.name).order_by(cost.desc()))
    return {"date": wanted.isoformat(), "timezone": "IST", "teams": [
        {"team": name, "requests": n, "spent_inr": round(spent, 4)}
        for name, n, spent in rows]}


async def team_budgets(session) -> list:
    teams = await session.scalars(select(Team).order_by(Team.spent_inr.desc()))
    return [{"team": t.name, "spent_inr": round(t.spent_inr, 4),
             "limit_inr": t.budget_inr, "tokens_used": t.tokens_used,
             "token_limit": t.token_budget} for t in teams]


async def recent_failures(session, limit: int = 10) -> list:
    rows = await session.execute(
        select(Trace, Team.name).join(Team, Team.id == Trace.team_id)
        .where(Trace.status >= 400).order_by(Trace.ts.desc())
        .limit(max(1, min(int(limit), 50))))
    return [{"time": datetime.fromtimestamp(t.ts, IST).isoformat("T", "seconds"),
             "team": team, "status": t.status, "provider": t.provider,
             "message": t.prompt[:100]} for t, team in rows]


async def platform_health(session, summarize, hours: float = 24) -> dict:
    since = time.time() - max(1.0, min(float(hours), 720.0)) * 3600
    traces = list(await session.scalars(select(Trace).where(
        Trace.ts >= since).order_by(Trace.ts.desc()).limit(50_000)))
    report = summarize(traces, {})
    del report["teams"]  # team_spend covers this, with names
    return report


async def run_tool(sessions, summarize, name: str, arguments: dict):
    async with sessions() as session:
        if name == "platform_health":
            return await platform_health(session, summarize, **arguments)
        tool = {"team_spend": team_spend, "team_budgets": team_budgets,
                "recent_failures": recent_failures}[name]
        return await tool(session, **arguments)


async def handle(message: dict, sessions, summarize) -> dict | None:
    """Answer one JSON-RPC message; None for notifications."""
    if "id" not in message:
        return None
    reply = {"jsonrpc": "2.0", "id": message["id"]}
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        reply["result"] = {
            "protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tomato-ai", "version": "1.0"}}
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name")
        if name not in [t["name"] for t in TOOLS]:
            reply["error"] = {"code": -32602, "message": "Unknown tool"}
            return reply
        try:
            data = await run_tool(sessions, summarize, name,
                                  params.get("arguments") or {})
            text, failed = json.dumps(data), False
        except (TypeError, ValueError) as exc:  # bad arguments from the model
            text, failed = str(exc), True
        reply["result"] = {"content": [{"type": "text", "text": text}],
                           "isError": failed}
    else:
        reply["error"] = {"code": -32601, "message": "Method not found"}
    return reply
