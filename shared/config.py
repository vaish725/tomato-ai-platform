"""Settings read from environment variables."""
import os
from dataclasses import dataclass, field

# name -> (OpenAI-compatible base URL, default model,
#          cost rank (1 = cheapest), quality rank (1 = best), typical seconds)
PROVIDER_DEFAULTS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai",
               "gemini-flash-lite-latest", 2, 1, 2.0),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b",
             1, 2, 0.5),
}


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str
    model: str
    cost_rank: int
    quality_rank: int
    latency: float


@dataclass(frozen=True)
class Settings:
    database_url: str
    eval_hooks: bool = False
    providers: dict[str, Provider] = field(default_factory=dict)


def load_settings(env=os.environ) -> Settings:
    # Only providers that have a key are enabled
    providers = {
        name: Provider(name, url, env[f"{name.upper()}_API_KEY"],
                       env.get(f"{name.upper()}_MODEL") or model, *ranks)
        for name, (url, model, *ranks) in PROVIDER_DEFAULTS.items()
        if env.get(f"{name.upper()}_API_KEY")
    }
    # Hosts usually hand out postgresql://, SQLAlchemy needs the async driver
    url = env.get("DATABASE_URL", "sqlite+aiosqlite:///tomato.db")
    url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    hooks = env.get("ENABLE_EVAL_HOOKS", "").lower() == "true"
    return Settings(url, hooks, providers)
