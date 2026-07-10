"""全局配置：从 .env 读取模型、LangFuse、Redis、检索参数。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CHUNKS_DIR = DATA_DIR / "chunks"
INDEX_DIR = DATA_DIR / "index"
MEMORY_DIR = DATA_DIR / "memory"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 大模型 / Embedding / Rerank
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    openai_base_url: str = Field(..., alias="OPENAI_BASE_URL")
    openai_default_model: str = Field("qwen-max", alias="OPENAI_DEFAULT_MODEL")
    embedding_model: str = Field("text-embedding-v3", alias="EMBEDDING_MODEL")
    rerank_model: str = Field("gte-rerank-v2", alias="RERANK_MODEL")

    # LangFuse
    langfuse_secret_key: str = Field("", alias="LANGFUSE_SECRET_KEY")
    langfuse_public_key: str = Field("", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_base_url: str = Field("", alias="LANGFUSE_BASE_URL")

    # Redis
    redis_url: str = Field("redis://localhost:6379/0", alias="REDIS_URL")

    # 检索参数
    chunk_size: int = Field(500, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(80, alias="CHUNK_OVERLAP")
    top_k_retrieve: int = Field(50, alias="TOP_K_RETRIEVE")
    top_k_rerank: int = Field(5, alias="TOP_K_RERANK")
    bm25_default_weight: float = Field(0.5, alias="BM25_DEFAULT_WEIGHT")
    vector_default_weight: float = Field(0.5, alias="VECTOR_DEFAULT_WEIGHT")

    def ensure_dirs(self) -> None:
        for d in (UPLOADS_DIR, CHUNKS_DIR, INDEX_DIR, MEMORY_DIR):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
