"""BM25 关键词检索（轻量化：rank_bm25 进程内实现，替代 ElasticSearch）。

中文使用 jieba 分词，保障金融专有名词（雇主责任险、可转债、质押回购等）精准召回。
"""
from __future__ import annotations

import pickle
from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from ..models import Chunk


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.cut_for_search(text) if t.strip() and len(t.strip()) > 1]


class BM25Index:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self._ids = [c.id for c in chunks]
        self._corpus = [tokenize(c.content) for c in chunks]
        self._bm25 = BM25Okapi(self._corpus) if self._corpus else None

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])[:k]
        return [(self._ids[i], float(s)) for i, s in ranked if s > 0]

    def save(self, path: Path) -> None:
        path.write_bytes(
            pickle.dumps({"ids": self._ids, "corpus": self._corpus})
        )

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        data = pickle.loads(path.read_bytes())
        self._ids = data["ids"]
        self._corpus = data["corpus"]
        self._bm25 = BM25Okapi(self._corpus) if self._corpus else None

    def __len__(self) -> int:
        return len(self._ids)
