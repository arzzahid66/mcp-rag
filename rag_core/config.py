"""All settings in one place. Values come from mcp_project/.env (or real env vars)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    # Secrets / connections
    openai_api_key: str = ""
    database_url: str = ""
    app_secret_key: str = "dev-only-change-me"
    pinecone_api_key: str = ""  # optional fallback

    # Models
    chat_model: str = "gpt-4.1-mini"
    judge_model: str = "gpt-4.1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # Pinecone
    pinecone_index: str = "rag-chatbot"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # RAG knobs
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    min_score: float = 0.25  # cosine score below this = "not relevant"

    # Auth
    session_hours: int = 12


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if s.openai_api_key:
        import os

        os.environ.setdefault("OPENAI_API_KEY", s.openai_api_key)
    return s
