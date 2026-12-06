"""Core request pipeline: cache -> route -> call with retry/fallback -> log.

Kept free of FastAPI so it is easy to unit-test and reuse in benchmark scripts.
"""
import time
import uuid

from .cache import SemanticCache
from .reliability import generate_with_fallback
from .router import Router
from .store import RequestStore

CACHEABLE_MAX_TEMP = 0.3  # only cache near-deterministic requests


class Gateway:
    def __init__(self, providers: dict, router: Router, cache: SemanticCache,
                 store: RequestStore, timeout: float = 30, retries: int = 2,
                 base_delay: float = 0.2):
        self.providers = providers  # keys: "openai", "groq", "local"
        self.router, self.cache, self.store = router, cache, store
        self.timeout, self.retries, self.base_delay = timeout, retries, base_delay

    def _chain(self, model: str, tier: str):
        p = self.providers
        forced = {"gpt-4o": "openai", "openai": "openai", "llama": "groq",
                  "groq": "groq", "local": "local"}.get(model.lower())
        if forced:
            first = forced
        else:
            first = "openai" if tier == "large" else "groq"
        order = [first] + [k for k in ("openai", "groq", "local") if k != first]
        # cheapest-first fallback after the primary: groq, local before openai
        if first != "openai":
            order = [first] + [k for k in ("groq", "local", "openai") if k != first]
        return [p[k] for k in order if k in p]

    async def handle(self, messages: list[dict], model: str = "auto",
                     temperature: float = 0.0, max_tokens: int | None = None) -> dict:
        t0 = time.perf_counter()
        query = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        cacheable = temperature <= CACHEABLE_MAX_TEMP

        if cacheable:
            hit = self.cache.lookup(query)
            if hit:
                entry, score = hit
                lat = (time.perf_counter() - t0) * 1000
                self.store.log(route="cache", provider="cache", model="cache", cache_hit=True,
                               latency_ms=lat, cost_usd=0.0, status="ok")
                return self._format(entry.response["text"], entry.response["model"],
                                    entry.response["prompt_tokens"],
                                    entry.response["completion_tokens"],
                                    {"route": "cache", "cache_hit": True,
                                     "similarity": round(score, 4), "cost_usd": 0.0,
                                     "latency_ms": round(lat, 1)})

        tier, p_large = self.router.decide(query)
        chain = self._chain(model, tier)
        try:
            out = await generate_with_fallback(chain, messages, temperature, max_tokens,
                                               self.timeout, self.retries, self.base_delay)
        except Exception:
            self.store.log(route=tier, provider="none", model="none", router_score=p_large,
                           latency_ms=(time.perf_counter() - t0) * 1000, status="error")
            raise

        r, prov = out.result, out.provider
        cost = prov.cost(r.prompt_tokens, r.completion_tokens)
        lat = (time.perf_counter() - t0) * 1000
        self.store.log(route=tier, provider=prov.name, model=r.model, cache_hit=False,
                       fallback_used=out.fallback_used, attempts=out.attempts,
                       router_score=p_large, latency_ms=lat, prompt_tokens=r.prompt_tokens,
                       completion_tokens=r.completion_tokens, cost_usd=cost)
        if cacheable:
            self.cache.add(query, {"text": r.text, "model": r.model,
                                   "prompt_tokens": r.prompt_tokens,
                                   "completion_tokens": r.completion_tokens})
        return self._format(r.text, r.model, r.prompt_tokens, r.completion_tokens,
                            {"route": tier, "provider": prov.name, "cache_hit": False,
                             "fallback_used": out.fallback_used, "attempts": out.attempts,
                             "router_score": round(p_large, 3), "cost_usd": round(cost, 6),
                             "latency_ms": round(lat, 1)})

    @staticmethod
    def _format(text, model, pt, ct, meta) -> dict:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                      "total_tokens": pt + ct},
            "gateway": meta,
        }
