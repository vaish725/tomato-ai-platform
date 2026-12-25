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

## Prompts and evals
On the control service, with `Authorization: Bearer $ADMIN_TOKEN`:
```
POST /api/prompts/{name}/versions  {"template": "Answer briefly about {{topic}}"}
POST /api/prompts/{name}/promote   {"version": 2}
PUT  /api/datasets/{name}          {"cases": [{"input": "...", "expected": "...", "variables": {}}]}
POST /api/evals                    {"prompt": "...", "dataset": "...", "versions": [1, 2], "models": ["..."]}
GET  /api/evals
```
Use a prompt through the gateway with `"prompt": {"name": "...", "variables": {}}` in the request.

## Status
| Feature | State |
|---|---|
| Chat completions, streaming, tool calls, team keys | Done |
| Routing policies, fallback, circuit breaker, chaos header | Done |
| Token and INR budgets, per-key rate limits, usage accounting | Done |
| PII redaction, blocked topics, JSON schema repair | Done |
| Per-team semantic cache with TTL and hit rate (`GET /v1/cache/stats`) | Done |
| Request traces (queue and worker), dashboard with p50/p95, errors, spend by team | Done |
| Prompt registry with promotion, eval datasets and comparison runs | Done |
| Agent | Pending |
