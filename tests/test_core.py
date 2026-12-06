import asyncio
import unittest

from app.cache import SemanticCache
from app.embeddings import HashEmbedder
from app.gateway import Gateway
from app.providers.base import ProviderError
from app.providers.mock import MockProvider
from app.reliability import call_with_retry, generate_with_fallback
from app.router import Router, heuristic_score
from app.store import RequestStore


def make_gateway(**mock_kw):
    providers = {
        "openai": MockProvider("openai", "gpt-4o", 2.5, 10.0),
        "groq": MockProvider("groq", "llama-3", 0.59, 0.79, **mock_kw),
        "local": MockProvider("local", "local", 0.0, 0.0),
    }
    gw = Gateway(providers, Router(), SemanticCache(HashEmbedder(), 0.9),
                 RequestStore(":memory:"), timeout=5, retries=1, base_delay=0.001)
    return gw, providers


class RouterTests(unittest.TestCase):
    def test_simple_goes_small(self):
        self.assertEqual(Router().decide("What is the capital of France?")[0], "small")

    def test_hard_goes_large(self):
        q = ("Explain step by step and compare the time complexity trade-off of two "
             "algorithms, then implement and debug this:\n```def f(x): return x```")
        self.assertEqual(Router().decide(q)[0], "large")
        self.assertGreater(heuristic_score(q), heuristic_score("hi"))


class CacheTests(unittest.TestCase):
    def test_hit_and_miss(self):
        c = SemanticCache(HashEmbedder(), 0.9)
        c.add("what is the capital of france", {"text": "Paris"})
        self.assertIsNotNone(c.lookup("what is the capital of france"))
        self.assertIsNone(c.lookup("explain quantum chromodynamics gauge symmetry"))


class ReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_succeeds(self):
        p = MockProvider("p", fail_first_n=2)
        res, attempts = await call_with_retry(
            p, [{"role": "user", "content": "hi"}], 0, None, 5, retries=2, base_delay=0.001)
        self.assertEqual(attempts, 3)

    async def test_fallback(self):
        bad, good = MockProvider("bad", fail_rate=1.0), MockProvider("good")
        out = await generate_with_fallback([bad, good], [{"role": "user", "content": "hi"}],
                                           0, None, 5, retries=1, base_delay=0.001)
        self.assertTrue(out.fallback_used)
        self.assertEqual(out.provider.name, "good")

    async def test_all_fail(self):
        with self.assertRaises(ProviderError):
            await generate_with_fallback([MockProvider("a", fail_rate=1.0)],
                                         [{"role": "user", "content": "hi"}],
                                         0, None, 5, retries=0, base_delay=0.001)


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_cache_second_call_is_free(self):
        gw, prov = make_gateway()
        msg = [{"role": "user", "content": "What is the capital of France?"}]
        r1 = await gw.handle(msg)
        r2 = await gw.handle(msg)
        self.assertFalse(r1["gateway"]["cache_hit"])
        self.assertTrue(r2["gateway"]["cache_hit"])
        self.assertEqual(r2["gateway"]["cost_usd"], 0.0)
        self.assertEqual(gw.store.summary()["requests"], 2)

    async def test_fallback_when_primary_down(self):
        gw, _ = make_gateway(fail_rate=1.0)  # groq always fails
        r = await gw.handle([{"role": "user", "content": "What is 2+2?"}])
        self.assertTrue(r["gateway"]["fallback_used"])
        self.assertNotEqual(r["gateway"]["provider"], "groq")

    async def test_forced_model(self):
        gw, _ = make_gateway()
        r = await gw.handle([{"role": "user", "content": "hi"}], model="gpt-4o")
        self.assertEqual(r["gateway"]["provider"], "openai")


if __name__ == "__main__":
    unittest.main()
