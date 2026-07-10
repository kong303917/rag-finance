"""RAG 评估指标：Hit Rate、MRR、答案准确率、幻觉率。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievalMetric:
    hit_rate: float
    mrr: float


def retrieval_metrics(
    retrieved_sources: list[str], relevant_sources: list[str], k: int = 5
) -> RetrievalMetric:
    """retrieved_sources: 检索返回的来源文件名列表（按排名）；relevant_sources: 标准答案来源。"""
    if not relevant_sources:
        return RetrievalMetric(hit_rate=1.0, mrr=1.0)
    rel = {s for s in relevant_sources}
    topk = retrieved_sources[:k]
    hit = 0.0
    mrr = 0.0
    for rank, src in enumerate(topk, start=1):
        if src in rel:
            hit = 1.0
            mrr = 1.0 / rank
            break
    return RetrievalMetric(hit_rate=hit, mrr=mrr)


def hallucination_flag(answer: str, has_retrieval: bool) -> bool:
    """简单幻觉判定：检索有结果但答案声称未覆盖，或检索无结果但答案强行作答。"""
    uncovered = "未覆盖" in answer or "未包含" in answer
    if has_retrieval and uncovered:
        return True
    if not has_retrieval and not uncovered and len(answer) > 20:
        return True
    return False
