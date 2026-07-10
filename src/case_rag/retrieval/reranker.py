"""重排序：BGE-Reranker 等价能力（DashScope gte-rerank 跨编码器精准打分）。

主路径：DashScope TextReRank（gte-rerank-v2），跨编码器语义关联度打分。
降级路径：向量余弦相似度（兜底，保证可用性）。
"""
from __future__ import annotations

from typing import Any

from ..config import get_settings
from ..llm.embeddings import EmbeddingClient
from ..logger import get_logger
from ..models import Chunk

logger = get_logger("case_rag.rerank")


class Reranker:
    def __init__(self) -> None:
        s = get_settings()
        self.model = s.rerank_model
        self._api_key = s.openai_api_key
        self._embedder = EmbeddingClient()
        self._available: bool | None = None

    def rerank(
        self, query: str, chunks: list[Chunk], top_k: int = 5
    ) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        if self._try_dashscope(query, chunks, top_k):
            return self._dashscope_results  # type: ignore[return-value]
        return self._fallback_cosine(query, chunks, top_k)

    def _try_dashscope(self, query: str, chunks: list[Chunk], top_k: int) -> bool:
        try:
            import dashscope
            from dashscope import TextReRank

            dashscope.api_key = self._api_key
            resp = TextReRank.call(
                model=self.model,
                query=query,
                documents=[c.content for c in chunks],
                top_n=min(top_k, len(chunks)),
                return_documents=False,
            )
            if resp.status_code != 200:
                logger.warning("DashScope rerank 失败(%s): %s，降级兜底", resp.status_code, resp.message)
                self._available = False
                return False
            results: list[tuple[Chunk, float]] = []
            for item in resp.output.results:
                idx = item["index"]
                results.append((chunks[idx], float(item["relevance_score"])))
            self._dashscope_results = results
            self._available = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("DashScope rerank 不可用，降级为向量余弦兜底: %s", exc)
            self._available = False
            return False

    def _fallback_cosine(self, query: str, chunks: list[Chunk], top_k: int) -> list[tuple[Chunk, float]]:
        q = self._embedder.embed_one(query)
        scored: list[tuple[Chunk, float]] = []
        for c in chunks:
            cv = self._embedder.embed_one(c.content)
            score = _cosine(q, cv)
            scored.append((c, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


def _cosine(a: list[float], b: list[float]) -> float:
    import numpy as np

    va, vb = np.asarray(a), np.asarray(b)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(va @ vb / (na * nb))
