"""Control plane tables and API key helpers."""
import hashlib
import secrets

from sqlalchemy import JSON, ForeignKey, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    # Null means unlimited
    rpm: Mapped[int | None]
    budget_inr: Mapped[float | None]
    token_budget: Mapped[int | None]
    # Running totals, checked against the budgets on every request
    tokens_used: Mapped[int] = mapped_column(default=0)
    spent_inr: Mapped[float] = mapped_column(default=0)
    blocked_topics: Mapped[list] = mapped_column(JSON, default=list)
    # Routing policy: cheapest, fastest or quality
    policy: Mapped[str] = mapped_column(default="fastest")


class ApiKey(Base):
    __tablename__ = "api_keys"
    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    # Only the hash is stored, so a database leak exposes no usable keys
    key_hash: Mapped[str] = mapped_column(unique=True, index=True)


class Trace(Base):
    """One gateway request; written by the worker, never on the hot path."""
    __tablename__ = "traces"
    id: Mapped[str] = mapped_column(primary_key=True)
    ts: Mapped[float] = mapped_column(index=True)
    team_id: Mapped[int] = mapped_column(index=True)
    route: Mapped[str]
    provider: Mapped[str | None]
    model: Mapped[str | None]
    status: Mapped[int]
    prompt_tokens: Mapped[int]
    completion_tokens: Mapped[int]
    cost_inr: Mapped[float]
    latency_ms: Mapped[float]
    cache: Mapped[str]
    fallback: Mapped[bool]
    stream: Mapped[bool]
    prompt: Mapped[str]  # last message, already redacted


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def create_team(session: AsyncSession, **fields) -> str:
    """Create a team with one key and return the plaintext key once."""
    team = Team(**fields)
    session.add(team)
    await session.flush()
    key = "tm-" + secrets.token_urlsafe(32)
    session.add(ApiKey(team_id=team.id, key_hash=hash_key(key)))
    await session.commit()
    return key


async def team_for_key(session: AsyncSession, key: str) -> Team | None:
    query = select(Team).join(ApiKey, ApiKey.team_id == Team.id)
    return await session.scalar(query.where(ApiKey.key_hash == hash_key(key)))


async def add_usage(session: AsyncSession, team_id: int, tokens: int,
                    cost: float):
    # Increment in SQL so concurrent requests do not overwrite each other
    await session.execute(update(Team).where(Team.id == team_id).values(
        tokens_used=Team.tokens_used + tokens,
        spent_inr=Team.spent_inr + cost))
    await session.commit()
