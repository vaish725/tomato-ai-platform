# Architecture

## Diagram
```mermaid
flowchart LR
    App[Apps and test clients] -->|/v1/chat/completions| GW[Gateway]
    Admin[Admin browser or MCP client] -->|admin token| CP[Control service]
    CP -->|playground and refund agent| GW
    GW -->|primary, then fallback| P[Gemini and Groq]
    GW -.->|shadow copy, after the reply| P
    GW -->|rate limits, cache| R[(Redis)]
    GW -->|keys, budgets, prompts, shadow results| DB[(Postgres)]
    GW -.->|trace, not awaited| R
    R -->|trace stream| W[Worker]
    W -->|traces, eval results| DB
    W -->|eval calls| GW
    CP --> DB
```

| Service | Job |
|---|---|
| `gateway` | Data plane: OpenAI-compatible endpoint. Runs every check and calls providers |
| `control` | Dashboard, admin API, MCP server, refund agent |
| `worker` | Writes traces to Postgres and runs eval jobs |

All LLM chat calls from the control service and the worker go through the gateway, so they are limited, billed and traced like any other client.

## Hot path
What a chat request waits for, in order:

1. Look up the API key and its team (Postgres).
2. Sliding window rate limit (Redis), then the budget check.
3. Render a registry prompt if one is named (Postgres).
4. Redact personal details, then check blocked topics and the response schema.
5. Order the providers by policy.
6. Semantic cache lookup (Redis, plus one embedding call on a non-identical question, 2 s timeout).
7. Call the provider, with retry and fallback.
8. Add tokens and cost to the team (Postgres) and store a cacheable answer (Redis).

The hot path ends when the reply is sent. The trace is published by a background task, the worker writes it to Postgres, and the shadow call starts only after the answer exists.

## Routing and circuit breaker
- Policies order providers by price (`cheapest`), moving average latency (`fastest`) or a fixed rank (`quality`). A named model goes to its provider first.
- A team can run an A/B test: each request is put in a group (by `user` hash, or at random), that group's provider is tried first, and the group is recorded in the trace. The setting is read in the same query as the API key.
- Each provider gets 2 attempts with backoff. A `retry-after` above 2 s, or a 401, 403 or 404, moves on at once. Connect timeout 5 s, read timeout 20 s.
- Streams can fall back only until the first chunk arrives. A later failure is reported inside the stream.
- The breaker opens after 5 consecutive failures (5xx, 429, timeout, 401, 403, 404). After 30 s one probe passes: success closes it, failure reopens it. If every circuit is open the gateway still tries, so it never refuses without asking a provider.

## How the cache avoids wrong answers
It prefers a miss over a wrong hit:
- Scoped per team. Model, parameters, earlier messages, numbers and negations (English and Hindi) must match exactly; only the wording of the last question is fuzzy.
- Similarity threshold 0.96, lifetime 1 hour, 100 entries per scope.
- Never cached: requests with tools, anything containing a redacted placeholder, and replies that did not finish normally.
- Skipped for chaos requests and `x-tomato-cache: off`. If embedding fails, only identical text matches.

## Guardrails
- Email, PAN, Indian phone and Aadhaar numbers are masked before anything else sees the request, including Devanagari digits and numbers written as Hindi words. Names are masked only after "मेरा नाम" or "mera naam". Addresses are not detected. Model replies are not redacted.
- Blocked topics are whole word matches on user messages.
- Invalid JSON output gets one repair retry, then a 422.
- The refund policy is enforced in the agent's tool code, not in its prompt.

## Data model
```mermaid
erDiagram
    teams ||--o{ api_keys : has
    teams ||--o{ traces : makes
    teams ||--o| shadows : "may trial"
    teams ||--o| split_tests : "may split"
    teams ||--o{ shadow_results : produces
    prompts ||--o{ prompt_versions : has
    orders ||--o| refunds : "may have"
    teams {
        int id
        string policy
        int rpm
        float budget_inr
        int token_budget
        float spent_inr
        int tokens_used
        json blocked_topics
    }
    api_keys {
        int team_id
        string key_hash
    }
    traces {
        string id
        float ts
        int team_id
        string provider
        int status
        float cost_inr
        float latency_ms
        string prompt
    }
    datasets {
        string name
        json cases
    }
    eval_runs {
        int id
        string status
        json config
        json results
    }
```
Redis holds the trace stream, rate limit windows, cache entries and cache hit counts.

## Trade-offs
| Choice | Gain | Cost |
|---|---|---|
| Budget checked before the call, charged after | No estimate or reservation needed | Concurrent requests can overshoot by what is in flight |
| Breaker and latency kept in process memory | No network call per request | Each gateway worker learns about failures on its own |
| Traces through a Redis stream | Database slowness does not delay replies | Traces appear a moment late, and are lost if Redis is down |
| Redis is required for rate limits and cache | Simple and fast | A Redis outage fails requests |
| `create_all` instead of migrations | Less code | New tables only; a changed column needs manual work |
| Cache entries compared one by one | No vector index to run | Fine at 100 entries per scope, not at much more |
| Single admin token | Nothing to manage | No per person accounts or audit trail |
| Test hooks behind `ENABLE_EVAL_HOOKS` | Automated tests can create teams | While enabled, anyone who can reach the gateway can create an unlimited team |

## What breaks first at 10x
1. Provider quotas: the free tiers cap requests long before the gateway is busy. Fix: paid tiers and more providers.
2. The single gateway process: all work shares one event loop, so CPU spikes show up in tail latency. Fix: more replicas, with breaker state shared in Redis.
3. The team row: every provider call updates its spend, so one busy team queues on a row lock. Fix: count in Redis and flush periodically.
4. The single trace worker: the stream is capped at 100,000 entries, after which the oldest are dropped. Fix: more consumers in the group.
5. Dashboard queries read up to 50,000 raw traces. Fix: rollup tables.
