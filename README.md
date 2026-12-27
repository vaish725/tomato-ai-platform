# Tomato AI Platform

An internal LLM gateway: one OpenAI-compatible endpoint for every team, with routing, fallback, budgets, guardrails, caching, traces, prompt evals and a dashboard. Design notes are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Live
| What | Address |
|---|---|
| Gateway | https://tomato-ai-platform-production-5cf3c7ae.up.railway.app |
| Dashboard | https://just-cooperation-production.up.railway.app |

Both providers run on free tiers, so a daily quota can run out; the gateway then falls back to the other one.

## Screenshots
Taken from a local run.

![Home: requests, response time, spend and failures](docs/screenshots/home.png)
![Try it: the refund agent and what happened to the message](docs/screenshots/try-it.png)
![Teams: spending limits and keys](docs/screenshots/teams.png)

## Feature status
| Requirement | What works | State |
|---|---|---|
| M1 Gateway | Chat completions, streaming, tool calls, 2 providers, team keys | Done |
| M2 Resilience | Routing policies, retries, fallback, circuit breaker, chaos header | Done |
| M3 Budgets | Token and INR budgets, per-key rate limits, usage accounting | Done |
| M4 Semantic cache | Per team, threshold and TTL, hit rate at `GET /v1/cache/stats` | Done |
| M5 Guardrails | PII redaction, blocked topics, JSON schema repair | Done |
| M6 Prompts and evals | Versioned prompts, promotion, datasets, comparison runs | Done |
| M7 Observability | Async traces, p50/p95, errors, spend by team | Done |
| M8 Reference agent | Refund agent with tools on a mock orders database | Done |
| G1 Admin UI | Teams, keys, budgets, policies | Done |
| G2 Load test | 50 concurrent streams, median overhead p95 under 50 ms | Done |
| G3 Shadow traffic | Comparison report | Done |
| Bonus: MCP server | Read-only platform questions | Done |
| Bonus: A/B routing | Online metrics per group | Done |
| Bonus: Hindi PII | Devanagari digits, numbers in words, names after "मेरा नाम"; not addresses | Done |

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
The gateway is on `http://localhost:8000` and the dashboard on `http://localhost:8001`. Without a provider key everything starts, but chat requests return 503. Without a Gemini key the cache matches identical text only. Every setting is listed with a comment in [.env.example](.env.example).

## Tests
Python 3.12 or newer. No keys or services needed.
```
pip install -r requirements.txt
python -m pytest
```

## Dashboard
Home, Requests (traces), Teams (keys, limits, policy), Instructions (prompts), Quality tests (evals), Silent trial (shadow), Split test (A/B) and Try it (chat and refund agent, with a simulated outage).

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
The refund policy is enforced by the tools: own orders only, delivered within 7 days or cancelled, one refund per order, above Rs 2000 goes to human review. **Reset refunds** on Try it (`POST /api/agent/reset`) clears them for the next tester.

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
| Staggered starts (default) | off | 6 / 10 / 36 |
| Staggered starts (default) | on | 8 / 14 / 50 |
| All 50 at the same instant (`JITTER=0`) | off | 8 / 24 / 41 |
| All 50 at the same instant | on | 12 / 46 / 60 |
| Same instant, 4 workers (`WORKERS=4`) | on | 8 / 18 / 25 |

The median run meets p95 under 50 ms in every case with one gateway worker, as deployed. Single runs on the laptop varied widely, with p95 reaching several hundred ms when the machine was busy.

Bursts got under the target by splitting provider connections into 8 small pools (httpx rescans its whole pool on every request) and installing `sniffio`.

## AI usage log
Built with an AI coding assistant (Claude Code). I set the scope and order of work, reviewed the running product, and decided what to commit. The assistant wrote code, tests and documentation and ran the checks.

| Date (Dec 2026) | Work done with the assistant |
|---|---|
| 22 | Gateway endpoint, team keys, test hooks, deployment setup |
| 23 | Routing, fallback, circuit breaker, budgets, rate limits, guardrails |
| 24 | Semantic cache, traces, metrics |
| 25 | Prompt registry, evals, refund agent, admin UI, load test, shadow traffic, MCP server |
| 26 | Hindi PII, UI polish, A/B routing, documentation |

Problems found by using the product and fixed: the chat invented phone numbers and emails (now constrained and filtered), pages were unclear to new users (rewritten in plain language), and the MCP tool was sent the wrong date across time zones (input restricted).

