"""检索结果融合：动态加权 + 倒数秩融合（RRF）。

- 问句分类：专有名词密集型 -> 提升 BM25 权重；语义泛化型 -> 提升向量权重
- 加权 RRF：score = Σ w_i * 1/(k + rank_i)，去重合并两路召回
"""
from __future__ import annotations

import re

import jieba

from ..config import get_settings

# 金融专有名词提示词（触发 BM25 加权）
_FIN_TERMS = {
    "可转债", "转股", "质押回购", "回购", "雇主责任险", "责任险", "险种", "保单",
    "理赔", "承保", "免赔额", "保费", "豁免", "赎回", "申购", "净值", "市盈率",
    "市净率", "标的", "做空", "做多", "杠杆", "保证金", "期权", "期货", "对冲",
    "债券", "股票", "基金", "ETF", "REITs", "利率", "国债", "信用债", "违约",
    "清算", "交割", "止损", "止盈", "蓝筹", "白马股", "IPO", "定增", "并购",
    "尽调", "风控", "合规", "反洗钱", "KYC",
}
# 语义泛化提示词（触发向量加权）
_SEM_CUES = {"怎么", "如何", "什么是", "是什么", "解释", "为什么", "原因", "区别",
             "比较", "分析", "影响", "意义", "概述", "谈谈", "理解", "原理"}


def classify_query(query: str) -> tuple[float, float]:
    """返回 (bm25_weight, vector_weight)，归一化到和为 1。"""
    s = get_settings()
    tokens = {t for t in jieba.cut(query) if t.strip()}
    term_hits = len(tokens & _FIN_TERMS)
    has_sem = any(c in query for c in _SEM_CUES)

    bm25_w, vec_w = s.bm25_default_weight, s.vector_default_weight
    if term_hits and not has_sem:
        # 专有名词密集型：BM25 0.7 / Vector 0.3
        bm25_w, vec_w = 0.7, 0.3
    elif has_sem and not term_hits:
        # 语义泛化型：BM25 0.3 / Vector 0.7
        bm25_w, vec_w = 0.3, 0.7
    elif term_hits and has_sem:
        bm25_w, vec_w = 0.6, 0.4

    total = bm25_w + vec_w
    return bm25_w / total, vec_w / total


def weighted_rrf(
    bm25_results: list[tuple[str, float]],
    vector_results: list[tuple[str, float]],
    bm25_weight: float,
    vector_weight: float,
    k: int = 60,
    top_n: int = 50,
) -> list[tuple[str, float]]:
    """加权倒数秩融合，返回 (chunk_id, fused_score) Top-N。"""
    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(bm25_results):
        scores[cid] = scores.get(cid, 0.0) + bm25_weight / (k + rank + 1)
    for rank, (cid, _) in enumerate(vector_results):
        scores[cid] = scores.get(cid, 0.0) + vector_weight / (k + rank + 1)
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return ranked[:top_n]
