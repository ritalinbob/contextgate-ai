"""Application configuration and model pricing table."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Approximate USD cost per 1M tokens: (input_cost, output_cost)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "google/gemini-2.5-flash": (0.15, 0.60),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "openrouter/free": (0.00, 0.00),
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    app_url: str = "https://gezahorvath.dev"
    app_title: str = "ContextGate AI"

    jwt_secret: str = "dev-insecure-secret-change-in-prod"
    jwt_algorithm: str = "HS256"
    enable_demo_tokens: bool = True

    fast_model: str = "google/gemini-2.5-flash-lite"
    reasoning_model: str = "anthropic/claude-sonnet-5.5"
    fallback_model: str = "openai/gpt-4o-mini"
    llm_timeout_seconds: float = 20.0

    corpus_dir: Path = Path("docs/corpus")
    db_path: Path = Path("/tmp/contextgate.db")
    min_relevance_score: float = 0.15
    hitl_confidence_threshold: float = 0.80


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
