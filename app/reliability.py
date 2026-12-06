import asyncio
import random
from dataclasses import dataclass

from .providers.base import LLMResult, Provider, ProviderError


@dataclass
class CallOutcome:
    result: LLMResult
    provider: Provider
    attempts: int          # total provider calls made, including failures
    fallback_used: bool


async def call_with_retry(provider: Provider, messages, temperature, max_tokens,
                          timeout, retries=2, base_delay=0.2):
    """Retry one provider with exponential backoff + jitter. Returns (result, attempts)."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            res = await provider.generate(messages, temperature, max_tokens, timeout)
            return res, attempt + 1
        except (ProviderError, asyncio.TimeoutError) as e:
            last = e
            if attempt < retries:
                await asyncio.sleep(base_delay * (2 ** attempt) + random.uniform(0, base_delay))
    raise ProviderError(f"{provider.name} failed after {retries + 1} attempts: {last}")


async def generate_with_fallback(chain: list[Provider], messages, temperature,
                                 max_tokens, timeout, retries=2, base_delay=0.2) -> CallOutcome:
    """Try providers in order. Each gets retries before moving to the next."""
    total, errors = 0, []
    for i, provider in enumerate(chain):
        try:
            res, n = await call_with_retry(provider, messages, temperature, max_tokens,
                                           timeout, retries, base_delay)
            return CallOutcome(res, provider, total + n, fallback_used=i > 0)
        except ProviderError as e:
            total += retries + 1
            errors.append(str(e))
    raise ProviderError("all providers failed: " + " | ".join(errors))
