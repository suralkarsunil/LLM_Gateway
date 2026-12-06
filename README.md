# LLM Gateway: smart routing, semantic cache, eval harness

An OpenAI-compatible gateway that sends each request to the cheapest model that can
answer it well, caches near-duplicate queries, and survives provider failures.

## Status

| Phase | Scope | State |
|-------|-------|-------|
| 1 | Gateway, providers, retry/fallback, semantic cache, cost logging, heuristic router | done |
| 2 | Benchmark set (200+ queries) + LLM-as-judge | todo |
| 3 | Train sklearn router on judged labels | script ready, needs data |
| 4 | Streamlit dashboard (Pandas/Matplotlib/Seaborn) | todo |
| 5 | Load test (Locust), Docker, AWS deploy | Dockerfile ready |
| 6 | Optional RAG mode (LangGraph) | todo |

## Quick start (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # USE_MOCK=1 by default
uvicorn app.main:app --reload
```

```bash
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is the capital of France?"}]}'
curl localhost:8000/v1/stats
```

Set `USE_MOCK=0` and add `OPENAI_API_KEY` / `GROQ_API_KEY` for real models.
Each response includes a `gateway` field: route, provider, cache hit, fallback, cost, latency.

## Architecture

request -> semantic cache -> router (small/large) -> provider chain with retry + fallback -> SQLite log

- `app/router.py`: heuristic now; swaps to the trained classifier when `data/router.joblib` exists
- `app/cache.py`: FAISS cosine cache (numpy fallback), only for temperature <= 0.3
- `app/reliability.py`: exponential backoff with jitter, ordered fallback chain
- `app/gateway.py`: the pipeline, independent of FastAPI so benchmarks can reuse it

## Tests

```bash
python -m unittest tests.test_core -v
```

## Results (fill with MEASURED numbers only)

| Strategy | Cost / 1k req | p95 latency | Quality (judge) |
|----------|---------------|-------------|-----------------|
| Always GPT-4o | | | |
| Router | | | |

## What failed and what I changed

(Write this as you go. It is the most valuable section for interviews.)
