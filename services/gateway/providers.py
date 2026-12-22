"""Provider selection and upstream calls (all providers speak OpenAI format)."""
import httpx

from shared.config import Provider


def select_provider(model: str, providers: dict[str, Provider]) -> Provider:
    # A known model goes to its owner; anything else (e.g. "auto") follows
    # team policy, which for now is the first enabled provider
    for provider in providers.values():
        if provider.model == model:
            return provider
    return next(iter(providers.values()))


async def send(client: httpx.AsyncClient, provider: Provider,
               body: dict) -> httpx.Response:
    """Return once headers arrive, so the body can be streamed through."""
    request = client.build_request(
        "POST", f"{provider.base_url}/chat/completions",
        json={**body, "model": provider.model},
        headers={"Authorization": f"Bearer {provider.api_key}"},
    )
    return await client.send(request, stream=True)
