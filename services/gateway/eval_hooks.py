"""Test hooks used by automated tests; mounted only when enabled."""
from fastapi import APIRouter, Request
from pydantic import BaseModel

from shared.db import create_team

router = APIRouter(prefix="/api/eval")


class TeamRequest(BaseModel):
    rpm: int | None = None
    budget_inr: float | None = None
    token_budget: int | None = None
    blocked_topics: list[str] = []


@router.post("/team")
async def new_team(request: Request, body: TeamRequest | None = None):
    fields = (body or TeamRequest()).model_dump()
    async with request.app.state.sessions() as session:
        return {"api_key": await create_team(session, name="eval", **fields)}


@router.get("/providers")
async def providers(request: Request):
    return {"providers": list(request.app.state.settings.providers)}
