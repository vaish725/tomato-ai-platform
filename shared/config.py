"""Settings read from environment variables."""
import os
from dataclasses import dataclass, field

# Redis stream between the gateway and the trace worker
TRACE_STREAM = "traces"

# name -> (OpenAI-compatible base URL, default model,
#          USD per 1M input and output tokens, quality rank (1 = best),
#          typical seconds)
PROVIDER_DEFAULTS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai",
               "gemini-flash-lite-latest", 0.25, 1.50, 1, 2.0),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b",
             0.075, 0.30, 2, 0.5),
}


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str
    model: str
    input_usd: float
    output_usd: float
    quality_rank: int
    latency: float


@dataclass(frozen=True)
class Settings:
    database_url: str
    eval_hooks: bool = False
    providers: dict[str, Provider] = field(default_factory=dict)
    redis_url: str = "redis://localhost:6379/0"
    usd_inr: float = 90
    # Cosine similarity needed for a semantic hit, and entry lifetime
    cache_threshold: float = 0.96
    cache_ttl: int = 3600
    admin_token: str = ""
    # Where the eval runner sends its model calls
    gateway_url: str = "http://localhost:8000"


def load_settings(env=os.environ) -> Settings:
    # Only providers that have a key are enabled
    # The base URL override points a provider at a proxy or a load test fake
    providers = {
        name: Provider(name, env.get(f"{name.upper()}_BASE_URL") or url,
                       env[f"{name.upper()}_API_KEY"],
                       env.get(f"{name.upper()}_MODEL") or model, *ranks)
        for name, (url, model, *ranks) in PROVIDER_DEFAULTS.items()
        if env.get(f"{name.upper()}_API_KEY")
    }
    # Hosts usually hand out postgresql://, SQLAlchemy needs the async driver
    url = env.get("DATABASE_URL", "sqlite+aiosqlite:///tomato.db")
    url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    hooks = env.get("ENABLE_EVAL_HOOKS", "").lower() == "true"
    return Settings(url, hooks, providers,
                    env.get("REDIS_URL") or Settings.redis_url,
                    float(env.get("USD_INR") or Settings.usd_inr),
                    float(env.get("CACHE_THRESHOLD")
                          or Settings.cache_threshold),
                    int(env.get("CACHE_TTL") or Settings.cache_ttl),
                    env.get("ADMIN_TOKEN", ""),
                    env.get("GATEWAY_URL") or Settings.gateway_url)
