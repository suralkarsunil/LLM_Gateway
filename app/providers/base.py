from abc import ABC, abstractmethod
from dataclasses import dataclass


class ProviderError(Exception):
    """Raised when a provider call fails (network, 5xx, timeout, rate limit)."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    latency_ms: float = 0.0


class Provider(ABC):
    name: str = "base"
    model: str = ""
    price_in: float = 0.0   # USD per 1M input tokens
    price_out: float = 0.0  # USD per 1M output tokens

    @abstractmethod
    async def generate(self, messages: list[dict], temperature: float,
                       max_tokens: int | None, timeout: float) -> LLMResult: ...

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000
