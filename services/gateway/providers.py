"""Provider selection and upstream calls (all providers speak OpenAI format)."""
import time

import httpx

from shared.config import Provider

FAILURE_THRESHOLD = 5   # consecutive failures that open the circuit
COOLDOWN = 30           # seconds open before one probe is allowed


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


class Health:
    """Circuit breaker and observed latency for one provider.

    Closed until FAILURE_THRESHOLD consecutive failures, then open. After
    COOLDOWN one probe passes (half-open): success closes, failure reopens.
    """

    def __init__(self, latency: float, clock=time.monotonic):
        self.latency, self.clock = latency, clock
        self.failures, self.opened_at = 0, 0.0

    @property
    def open(self) -> bool:
        return self.failures >= FAILURE_THRESHOLD

    def allow(self) -> bool:
        if not self.open:
            return True
        if self.clock() - self.opened_at < COOLDOWN:
            return False
        self.opened_at = self.clock()  # only one probe per cooldown
        return True

    def success(self, seconds: float):
        self.failures = 0
        # Moving average drives the "fastest" policy
        self.latency = 0.8 * self.latency + 0.2 * seconds

    def failure(self):
        self.failures += 1
        if self.open:
            self.opened_at = self.clock()
