import os
from dataclasses import dataclass


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    local_model: str = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    openai_price_in: float = _f("OPENAI_PRICE_IN", "2.50")
    openai_price_out: float = _f("OPENAI_PRICE_OUT", "10.00")
    groq_price_in: float = _f("GROQ_PRICE_IN", "0.59")
    groq_price_out: float = _f("GROQ_PRICE_OUT", "0.79")
    cache_threshold: float = _f("CACHE_THRESHOLD", "0.92")
    embedder: str = os.getenv("EMBEDDER", "st")
    request_timeout_s: float = _f("REQUEST_TIMEOUT_S", "30")
    max_retries: int = int(os.getenv("MAX_RETRIES", "2"))
    use_mock: bool = os.getenv("USE_MOCK", "1") == "1"
    db_path: str = os.getenv("DB_PATH", "data/gateway.db")
    router_model_path: str = os.getenv("ROUTER_MODEL_PATH", "data/router.joblib")
