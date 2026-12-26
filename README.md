# Tomato AI Platform

OpenAI-compatible LLM gateway.

## Setup
```
cp .env.example .env   # add provider keys
docker compose up --build
```

## Tests
```
pip install -r requirements.txt
python -m pytest
```

## Test logins
With `ENABLE_EVAL_HOOKS=true`, `POST /api/eval/team` returns a new API key.

Dashboard: `http://localhost:8001`, token from `ADMIN_TOKEN` (local default `local-admin`).

## Admin UI
The dashboard has pages for overview, traces, teams, prompts, evals and a playground.
Teams shows a budget card per team and edits keys, rate limits, budgets, blocked topics and routing policy. Changes apply to the next request.
Playground sends a chat or refund agent request, optionally failing a provider, and shows what the gateway did with it.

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
Use the Playground page, or `POST /api/agent/refund` on the control service:
```
{"customer": "asha", "message": "Refund order ORD-1001, it arrived cold"}
```
Every model call goes through the gateway as team `refund-agent`, so it shows up in traces.
The refund policy is enforced by the tools: own orders only, delivered within 7 days or cancelled, one refund per order, above Rs 2000 goes to human review.

## Shadow traffic
The Silent trial page (or `PUT /api/teams/{id}/shadow`) also sends a share of a team's messages to a second provider after the user has been answered. `GET /api/shadow` compares the two on failures, latency, cost and wording overlap. Trial calls use provider quota but are not charged to the team, and are skipped when 20 are already running.

## MCP server
The control service answers MCP at `POST /mcp` with the admin token, so an assistant can be asked "which team spent the most yesterday?". Tools are read-only: `team_spend`, `platform_health`, `team_budgets`, `recent_failures`. Days are in IST.

```
claude mcp add --transport http tomato <control-url>/mcp --header "Authorization: Bearer <ADMIN_TOKEN>"
```

## Load test
`python tests/loadtest.py` runs 50 concurrent streams (1000 requests) through the gateway with Postgres and Redis, against a fake provider. Set `DATABASE_URL` and `REDIS_URL` first.
Overhead is client time minus provider time, on a 10 core laptop with Docker, one gateway worker as deployed:

| Traffic | Cache | First token p50 / p95 / p99 (ms) |
|---|---|---|
| Staggered starts (default) | off | 7 / 32 / 77 |
| Staggered starts (default) | on | 11 / 37 / 159 |
| All 50 at the same instant (`JITTER=0`) | off | 8 / 110 / 324 |
| All 50 at the same instant, 4 workers | off | 6 / 19 / 334 |

The target of p95 under 50 ms holds for staggered traffic. A simultaneous burst queues on one event loop; more workers (`WORKERS=4`) fix the p95, at the price of a circuit breaker per worker.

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
| Load test with 50 concurrent streams | Done |
| Shadow traffic with comparison report | Done |
| MCP server over the platform | Done |
