"""Embedding 客户端：DashScope OpenAI 兼容协议，带批处理。"""
from __future__ import annotations

from openai import OpenAI

from ..config import get_settings
from ..logger import get_logger

logger = get_logger("case_rag.embeddings")


class EmbeddingClient:
    def __init__(self) -> None:
        s = get_settings()
        self._client = OpenAI(api_key=s.openai_api_key, base_url=s.openai_base_url)
        self.model = s.embedding_model
        self._batch = 25

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            batch = texts[i : i + self._batch]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            out.extend([d.embedding for d in resp.data])
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
