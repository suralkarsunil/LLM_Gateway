import time

from .base import LLMResult, Provider, ProviderError


class OpenAICompatProvider(Provider):
    """Works for OpenAI and Groq, since both expose /chat/completions."""

    def __init__(self, name, base_url, api_key, model, price_in, price_out):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.price_in = price_in
        self.price_out = price_out

    async def generate(self, messages, temperature, max_tokens, timeout):
        import httpx  # lazy import so unit tests don't need it

        if not self.api_key:
            raise ProviderError(f"{self.name}: missing API key")
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        headers = {"Authorization": f"Bearer {self.api_key}"}
        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(f"{self.base_url}/chat/completions",
                                      json=payload, headers=headers)
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: network error: {e}") from e
        if r.status_code >= 400:
            raise ProviderError(f"{self.name}: HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        usage = data.get("usage", {})
        return LLMResult(
            text=data["choices"][0]["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            model=self.model,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
