from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .cache import SemanticCache
from .config import Settings
from .embeddings import get_embedder
from .gateway import Gateway
from .providers.base import ProviderError
from .providers.hf_local import HFLocalProvider
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider
from .router import Router
from .store import RequestStore


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "auto"
    messages: list[Message] = Field(min_length=1)
    temperature: float = 0.0
    max_tokens: int | None = None
    stream: bool = False


def build_gateway(s: Settings) -> Gateway:
    if s.use_mock:
        providers = {
            "openai": MockProvider("openai", "mock-gpt-4o", 2.5, 10.0),
            "groq": MockProvider("groq", "mock-llama-3", 0.59, 0.79),
            "local": MockProvider("local", "mock-local", 0.0, 0.0),
        }
    else:
        providers = {
            "openai": OpenAICompatProvider("openai", "https://api.openai.com/v1",
                                           s.openai_api_key, s.openai_model,
                                           s.openai_price_in, s.openai_price_out),
            "groq": OpenAICompatProvider("groq", "https://api.groq.com/openai/v1",
                                         s.groq_api_key, s.groq_model,
                                         s.groq_price_in, s.groq_price_out),
            "local": HFLocalProvider(s.local_model),
        }
    return Gateway(providers, Router(model_path=s.router_model_path),
                   SemanticCache(get_embedder(s.embedder), s.cache_threshold),
                   RequestStore(s.db_path), s.request_timeout_s, s.max_retries)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.gateway = build_gateway(Settings())
    yield


app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/stats")
async def stats():
    return app.state.gateway.store.summary()


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    if req.stream:
        raise HTTPException(400, "stream=true is not supported yet")
    try:
        return await app.state.gateway.handle(
            [m.model_dump() for m in req.messages], req.model, req.temperature, req.max_tokens)
    except ProviderError as e:
        raise HTTPException(502, str(e)) from e
