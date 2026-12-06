import asyncio
import time

from .base import LLMResult, Provider, ProviderError


class HFLocalProvider(Provider):
    """Small local Hugging Face model. Free to run, used as last-resort fallback."""

    name = "local"
    price_in = 0.0
    price_out = 0.0

    def __init__(self, model: str):
        self.model = model
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline  # lazy: heavy import
            self._pipe = pipeline("text-generation", model=self.model)
        return self._pipe

    def _run(self, messages, max_tokens):
        pipe = self._load()
        out = pipe(messages, max_new_tokens=max_tokens or 256)
        return out[0]["generated_text"][-1]["content"]

    async def generate(self, messages, temperature, max_tokens, timeout):
        start = time.perf_counter()
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(self._run, messages, max_tokens), timeout)
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"local: {e}") from e
        return LLMResult(text=text,
                         prompt_tokens=sum(len(m["content"].split()) for m in messages),
                         completion_tokens=len(text.split()), model=self.model,
                         latency_ms=(time.perf_counter() - start) * 1000)
