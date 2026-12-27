"""Control plane tables and API key helpers."""
import hashlib
import re
import time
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


class SplitTest(Base):
    """A/B routing: a share of a team's traffic goes to provider_b."""
    __tablename__ = "split_tests"
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"),
                                         primary_key=True)
    provider_a: Mapped[str]
    provider_b: Mapped[str]
    percent_b: Mapped[int]
    since: Mapped[float]  # changing the test starts a fresh comparison


class Shadow(Base):
    """Also send a share of a team's traffic to a second provider."""
    __tablename__ = "shadows"
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"),
                                         primary_key=True)
    provider: Mapped[str]
    percent: Mapped[int]


class ShadowResult(Base):
    """One message answered by both; only the live answer reached the user."""
    __tablename__ = "shadow_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[float]
    team_id: Mapped[int] = mapped_column(index=True)
    live_provider: Mapped[str]
    shadow_provider: Mapped[str]
    prompt: Mapped[str]  # both texts are stored redacted
    live_text: Mapped[str]
    shadow_text: Mapped[str]
    live_ms: Mapped[float]
    shadow_ms: Mapped[float]
    live_cost_inr: Mapped[float]
    shadow_cost_inr: Mapped[float]
    ok: Mapped[bool]  # whether the shadow call succeeded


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


class Prompt(Base):
    """Which version of a prompt is live; promoting only changes this row."""
    __tablename__ = "prompts"
    name: Mapped[str] = mapped_column(primary_key=True)
    live: Mapped[int]


class PromptVersion(Base):
    __tablename__ = "prompt_versions"
    name: Mapped[str] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(primary_key=True)
    template: Mapped[str]  # variables are written as {{name}}


class Dataset(Base):
    __tablename__ = "datasets"
    name: Mapped[str] = mapped_column(primary_key=True)
    cases: Mapped[list] = mapped_column(JSON)


class EvalRun(Base):
    __tablename__ = "eval_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[float]
    status: Mapped[str]  # queued, running, done or failed
    config: Mapped[dict] = mapped_column(JSON)
    results: Mapped[list] = mapped_column(JSON, default=list)


class Order(Base):
    """Mock orders database used by the refund agent."""
    __tablename__ = "orders"
    id: Mapped[str] = mapped_column(primary_key=True)
    customer: Mapped[str] = mapped_column(index=True)
    item: Mapped[str]
    amount_inr: Mapped[float]
    status: Mapped[str]  # delivered, in_transit or cancelled
    delivered_days_ago: Mapped[int | None]


class Refund(Base):
    __tablename__ = "refunds"
    order_id: Mapped[str] = mapped_column(
        ForeignKey("orders.id"), primary_key=True)
    amount_inr: Mapped[float]
    reason: Mapped[str]
    status: Mapped[str]  # issued or pending_review
    ts: Mapped[float]


ORDERS = [  # id, customer, item, amount, status, delivered days ago
    ("ORD-1001", "asha", "Paneer biryani", 320, "delivered", 1),
    ("ORD-1002", "asha", "Party platter", 3400, "delivered", 2),
    ("ORD-1003", "asha", "Masala dosa", 140, "in_transit", None),
    ("ORD-2001", "ravi", "Veg thali", 250, "delivered", 30),
    ("ORD-2002", "ravi", "Margherita pizza", 450, "cancelled", None),
]


async def seed_orders(session: AsyncSession):
    fields = ("id", "customer", "item", "amount_inr", "status",
              "delivered_days_ago")
    if not await session.scalar(select(Order).limit(1)):
        session.add_all(Order(**dict(zip(fields, row))) for row in ORDERS)
        await session.commit()


SAMPLE = "support-reply-sample"
SAMPLE_VERSIONS = [
    "You answer customer questions for Tomato, a food delivery app. "
    "Be helpful.",
    "You are Tomato's support assistant. Facts: delivery takes about 30 "
    "minutes; online payment is by UPI or card; refunds can be requested "
    "within 7 days of delivery. Answer from these facts in one short sentence.",
]
SAMPLE_CASES = [  # question, text the answer must contain
    ("How long does delivery usually take?", "30"),
    ("Which online payment options do you accept?", "UPI"),
    ("How many days do I have to ask for a refund?", "7"),
]


async def seed_sample(session: AsyncSession):
    """Example instruction and test, so a fresh install is not empty."""
    if await session.get(Prompt, SAMPLE):
        return
    session.add(Prompt(name=SAMPLE, live=2))
    session.add_all(PromptVersion(name=SAMPLE, version=n, template=text)
                    for n, text in enumerate(SAMPLE_VERSIONS, 1))
    dataset = SAMPLE + "-questions"
    session.add(Dataset(name=dataset, cases=[
        {"input": q, "expected": e, "variables": {}} for q, e in SAMPLE_CASES]))
    # Queued, not scored: the worker produces real results
    session.add(EvalRun(ts=time.time(), status="queued", config={
        "prompt": SAMPLE, "dataset": dataset, "versions": [1, 2],
        "models": ["gemini-flash-lite-latest", "openai/gpt-oss-20b"]}))
    await session.commit()


async def render_prompt(session: AsyncSession, ref: dict) -> tuple[str, str]:
    """Return (text, "name@version"); the live version unless one is named."""
    name = ref.get("name") if isinstance(ref, dict) else None
    if not isinstance(name, str):
        raise ValueError("prompt.name is required")
    version = ref.get("version")
    if version is None:
        live = await session.get(Prompt, name)
        version = live.live if live else None
    found = (await session.get(PromptVersion, (name, version))
             if isinstance(version, int) else None)
    if not found:
        raise ValueError(f"unknown prompt '{name}'")
    variables = ref.get("variables") or {}

    def value(match):
        if match[1] not in variables:
            raise ValueError(f"missing prompt variable '{match[1]}'")
        return str(variables[match[1]])

    text = re.sub(r"\{\{\s*(\w+)\s*\}\}", value, found.template)
    return text, f"{name}@{version}"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def create_team(session: AsyncSession, **fields) -> str:
    """Create a team with one key and return the plaintext key once."""
    team = Team(**fields)
    session.add(team)
    await session.flush()
    return await issue_key(session, team)


async def issue_key(session: AsyncSession, team: Team) -> str:
    key = "tm-" + secrets.token_urlsafe(32)
    session.add(ApiKey(team_id=team.id, key_hash=hash_key(key)))
    await session.commit()
    return key


async def team_for_key(session: AsyncSession, key: str):
    """(team, its split test or None) for a key, in a single query."""
    query = (select(Team, SplitTest).join(ApiKey, ApiKey.team_id == Team.id)
             .outerjoin(SplitTest, SplitTest.team_id == Team.id))
    row = (await session.execute(
        query.where(ApiKey.key_hash == hash_key(key)))).first()
    return (row[0], row[1]) if row else (None, None)


async def add_usage(session: AsyncSession, team_id: int, tokens: int,
                    cost: float):
    # Increment in SQL so concurrent requests do not overwrite each other
    await session.execute(update(Team).where(Team.id == team_id).values(
        tokens_used=Team.tokens_used + tokens,
        spent_inr=Team.spent_inr + cost))
    await session.commit()
