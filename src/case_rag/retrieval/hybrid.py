"""混合检索编排：BM25 + Vector 双路召回 -> 加权 RRF 融合 -> Rerank 精排。"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import get_settings
from ..indexing.store import IndexManager
from ..logger import get_logger
from ..models import RetrievalResult
from .fusion import classify_query, weighted_rrf
from .reranker import Reranker

logger = get_logger("case_rag.hybrid")


@dataclass
class RetrievalTrace:
    bm25_weight: float = 0.0
    vector_weight: float = 0.0
    bm25_hits: int = 0
    vector_hits: int = 0
    fused_candidates: int = 0
    final: int = 0
    sources: list[str] = field(default_factory=list)


class HybridRetriever:
    def __init__(self, store: IndexManager) -> None:
        self.store = store
        self.reranker = Reranker()
        self._s = get_settings()

    def retrieve(self, query: str, top_k: int | None = None) -> tuple[list[RetrievalResult], RetrievalTrace]:
        s = self._s
        top_k = top_k or s.top_k_rerank
        trace = RetrievalTrace()

        # 1. 动态权重
        bm25_w, vec_w = classify_query(query)
        trace.bm25_weight, trace.vector_weight = round(bm25_w, 3), round(vec_w, 3)

        # 2. 双路召回
        bm25_res = self.store.bm25_index.search(query, k=s.top_k_retrieve)
        vec_res = self.store.vector_index.search(query, k=s.top_k_retrieve)
        trace.bm25_hits, trace.vector_hits = len(bm25_res), len(vec_res)

        # 3. 加权 RRF 融合
        fused = weighted_rrf(
            bm25_res, vec_res, bm25_w, vec_w, top_n=s.top_k_retrieve
        )
        trace.fused_candidates = len(fused)
        candidates = self.store.get_many([cid for cid, _ in fused])
        if not candidates:
            logger.warning("检索无召回结果: %s", query)
            return [], trace

        # 4. Rerank 精排
        reranked = self.reranker.rerank(query, candidates, top_k=top_k)

        # 5. 组装结果（溯源）
        results: list[RetrievalResult] = []
        for rank, (chunk, score) in enumerate(reranked):
            results.append(
                RetrievalResult(chunk=chunk, score=score, source_path=chunk.source, rank=rank + 1)
            )
        trace.final = len(results)
        trace.sources = [r.chunk.source for r in results]
        logger.info(
            "检索完成 query=%r | 权重(BM25:%.2f/Vec:%.2f) | 召回 bm25=%d vec=%d 融合=%d -> 精排=%d",
            query, bm25_w, vec_w, trace.bm25_hits, trace.vector_hits,
            trace.fused_candidates, trace.final,
        )
        return results, trace
