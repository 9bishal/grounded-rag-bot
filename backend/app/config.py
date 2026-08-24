"""
Central configuration. All tunables come from environment variables so the
system can be reconfigured without code changes (see .env.example).
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    app_name: str = "domain-knowledge-bot"

    # LLM (Groq)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_s: float = 30.0
    groq_max_retries: int = 2

    # Cost routing: simple grounded lookups go to the fast/cheap model,
    # complex synthesis stays on the main model. Routing itself is a
    # deterministic heuristic — no extra LLM call, no added latency.
    enable_model_routing: bool = True
    groq_fast_model: str = "openai/gpt-oss-20b"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Retrieval
    top_k: int = 12
    rerank_top_k: int = 5
    max_context_tokens: int = 5000

    # Cache
    enable_response_cache: bool = True
    enable_retrieval_cache: bool = True
    enable_embedding_cache: bool = True
    cache_ttl: int = 600

    # Storage
    chroma_persist_dir: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    max_file_size_mb: int = 25

    # Cost (per-model pricing, USD per 1M tokens; kept configurable, never hardcoded silently)
    groq_input_cost_per_million: float = 0.15
    groq_output_cost_per_million: float = 0.60
    groq_fast_input_cost_per_million: float = 0.075
    groq_fast_output_cost_per_million: float = 0.30


@lru_cache
def get_settings() -> Settings:
    return Settings()
