# Tomato AI Platform

An internal LLM gateway: one OpenAI-compatible endpoint for every team, with routing, fallback, budgets, guardrails, caching, traces, prompt evals and a dashboard. Design notes are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Live
| What | Address |
|---|---|
| Gateway | https://tomato-ai-platform-production-5cf3c7ae.up.railway.app |
| Dashboard | https://just-cooperation-production.up.railway.app |

Both providers run on free tiers, so a daily quota can run out; the gateway then falls back to the other one.

## Test logins
- **Dashboard:** the live admin token is sent with the submission and is not stored in this repository. Locally it is `local-admin`.
- **Gateway:** get an API key from the test hook, then call it like OpenAI.
```
GATEWAY=https://tomato-ai-platform-production-5cf3c7ae.up.railway.app
curl -X POST $GATEWAY/api/eval/team
curl $GATEWAY/v1/chat/completions -H "Authorization: Bearer <api_key>" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hi"}]}'
```
Add `-H "X-Tomato-Chaos: fail-provider=groq"` to watch the fallback. `POST /api/eval/team` also accepts `{"rpm": 5, "budget_inr": 1, "blocked_topics": ["politics"]}`.

## Setup
Needs Docker.
```
cp .env.example .env   # add GEMINI_API_KEY and/or GROQ_API_KEY
docker compose up --build
```
The gateway is on `http://localhost:8000` and the dashboard on `http://localhost:8001`. Without a provider key everything starts, but chat requests return 503. Every setting is listed with a comment in [.env.example](.env.example).

## Tests
Python 3.12 or newer. No keys or services needed.
```
pip install -r requirements.txt
python -m pytest
```

## Admin UI
| Page | What it does |
|---|---|
| Home | Requests, response time, spend, failures, saved answers |
| Requests | Every request and what happened to it |
| Teams | Keys, rate limits, budgets, blocked topics, routing policy |
| Instructions | Prompt versions and which one is live |
| Quality tests | Compare prompt versions across models |
| Silent trial | Shadow traffic setup and comparison |
| Split test | A/B routing setup and comparison |
| Try it | Chat or refund agent, with a simulated outage, showing what the gateway did |

## Prompts and evals
On the control service, with `Authorization: Bearer $ADMIN_TOKEN`:
```
POST /api/prompts/{name}/versions  {"template": "Answer briefly about {{topic}}"}
POST /api/prompts/{name}/promote   {"version": 2}
PUT  /api/datasets/{name}          {"cases": [{"input": "...", "expected": "...", "variables": {}}]}
POST /api/evals                    {"prompt": "...", "dataset": "...", "versions": [1, 2], "models": ["..."]}
GET  /api/evals
```
A fresh install has a sample instruction, `support-reply-sample`, with two versions and one queued test that the worker runs.

Use a prompt through the gateway with `"prompt": {"name": "...", "variables": {}}` in the request.

## Refund agent
Use Try it in the dashboard, or `POST /api/agent/refund` on the control service:
```
{"customer": "asha", "message": "Refund order ORD-1001, it arrived cold"}
```
Every model call goes through the gateway as team `refund-agent`, so it shows up in traces.
The refund policy is enforced by the tools: own orders only, delivered within 7 days or cancelled, one refund per order, above Rs 2000 goes to human review.

## A/B routing
The Split test page (or `PUT /api/teams/{id}/split` with `{"provider_a": "gemini", "provider_b": "groq", "percent_b": 50}`) sends a share of a team's messages to each provider. It applies to requests that leave the model to the gateway; a `user` field keeps each user in one group, and the reply carries `x-tomato-arm`. The semantic cache is off for the team while a test runs. `GET /api/split` compares failures, backup use, latency and cost.

## Shadow traffic
The Silent trial page (or `PUT /api/teams/{id}/shadow`) also sends a share of a team's messages to a second provider after the user has been answered. `GET /api/shadow` (control service, admin token) compares the two on failures, latency, cost and wording overlap. Trial calls use provider quota but are not charged to the team, and are skipped when 20 are already running.

## MCP server
The control service answers MCP at `POST /mcp` with the admin token, so an assistant can be asked "which team spent the most yesterday?". Tools are read-only: `team_spend`, `platform_health`, `team_budgets`, `recent_failures`. Days are in IST.

```
claude mcp add --transport http tomato <control-url>/mcp --header "Authorization: Bearer <ADMIN_TOKEN>"
```

## Load test
`tests/loadtest.py` runs 50 concurrent streams (1000 requests) through the gateway with Postgres and Redis, against a fake provider.
```
docker run -d -e POSTGRES_USER=tomato -e POSTGRES_PASSWORD=tomato -p 55432:5432 pgvector/pgvector:pg16
docker run -d -p 56379:6379 redis:7-alpine
DATABASE_URL=postgresql://tomato:tomato@localhost:55432/tomato REDIS_URL=redis://localhost:56379/0 python tests/loadtest.py
```
Overhead is client time minus provider time, timed from the moment the request is written. Measured on a 10 core laptop, median of 5 runs:

| Traffic | Cache | First token p50 / p95 / p99 (ms) |
|---|---|---|
| Staggered starts (default) | off | 6 / 11 / 35 |
| Staggered starts (default) | on | 8 / 14 / 62 |
| All 50 at the same instant (`JITTER=0`) | off | 7 / 17 / 23 |
| All 50 at the same instant | on | 14 / 43 / 53 |
| Same instant, 4 workers (`WORKERS=4`) | on | 8 / 15 / 18 |

The median run meets p95 under 50 ms in every case with one gateway worker, as deployed. Single runs on the laptop varied widely, with p95 reaching several hundred ms when the machine was busy.

Two changes got simultaneous bursts under the target: the provider client uses 8 small connection pools, because httpx rescans its whole pool on every request, and `sniffio` is installed, because httpx otherwise searches the disk for it on every call.

## AI usage log
Built with an AI coding assistant (Claude Code). I set the scope and order of work, reviewed the running product, and decided what to commit. The assistant wrote code, tests and documentation and ran the checks.

| Date (Dec 2026) | Work done with the assistant |
|---|---|
| 22 | Gateway endpoint, team keys, test hooks, deployment setup |
| 23 | Routing, fallback, circuit breaker, budgets, rate limits, guardrails |
| 24 | Semantic cache, traces, metrics |
| 25 | Prompt registry, evals, refund agent, admin UI, load test, shadow traffic, MCP server |
| 26 | Hindi PII, UI polish, documentation |

Problems found by using the product and fixed: the chat invented phone numbers and emails (now constrained and filtered), pages were unclear to new users (rewritten in plain language), and the MCP tool was sent the wrong date across time zones (input restricted).

## Status
| Feature | State |
|---|---|
| Chat completions, streaming, tool calls, team keys | Done |
| Routing policies, fallback, circuit breaker, chaos header | Done |
| Token and INR budgets, per-key rate limits, usage accounting | Done |
| PII redaction, blocked topics, JSON schema repair | Done |
| Hindi PII: Devanagari digits, numbers in words, names after "मेरा नाम" (addresses not covered) | Done |
| Per-team semantic cache with TTL and hit rate (`GET /v1/cache/stats`) | Done |
| Request traces (queue and worker), dashboard with p50/p95, errors, spend by team | Done |
| Prompt registry with promotion, eval datasets and comparison runs | Done |
| Refund agent with tools on a mock orders database | Done |
| Admin UI for teams, keys, budgets and policies | Done |
| Load test with 50 concurrent streams | Done; median p95 under 50 ms |
| Shadow traffic with comparison report | Done |
| MCP server over the platform | Done |
| A/B routing | Done |
