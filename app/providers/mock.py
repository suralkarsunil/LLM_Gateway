import asyncio
import random
import time

from .base import LLMResult, Provider, ProviderError


class MockProvider(Provider):
    """Fake provider for development and tests. No API keys, no network."""

    def __init__(self, name="mock", model="mock-1", price_in=1.0, price_out=2.0,
                 fail_rate=0.0, delay_s=0.0, fail_first_n=0):
        self.name, self.model = name, model
        self.price_in, self.price_out = price_in, price_out
        self.fail_rate, self.delay_s = fail_rate, delay_s
        self.fail_first_n = fail_first_n
        self.calls = 0

    async def generate(self, messages, temperature, max_tokens, timeout):
        self.calls += 1
        start = time.perf_counter()
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.calls <= self.fail_first_n or random.random() < self.fail_rate:
            raise ProviderError(f"{self.name}: simulated failure")
        prompt = messages[-1]["content"]
        text = f"[{self.name}] answer to: {prompt[:80]}"
        return LLMResult(text=text,
                         prompt_tokens=sum(len(m["content"].split()) for m in messages),
                         completion_tokens=len(text.split()), model=self.model,
                         latency_ms=(time.perf_counter() - start) * 1000)
