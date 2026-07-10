"""长期记忆：文件级 JSONL 持久化（轻量化方案中替代 ElasticSearch）。

沉淀历史优质问答对，支持跨会话相似问题召回复用。
"""
from __future__ import annotations

import json
import time

from ..config import MEMORY_DIR
from ..indexing.bm25_index import tokenize
from ..logger import get_logger
from rank_bm25 import BM25Okapi

logger = get_logger("case_rag.memory.long")

_LONG_FILE = MEMORY_DIR / "long_term.jsonl"


class LongTermMemory:
    def __init__(self) -> None:
        self._records: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self.load()

    def add(self, question: str, answer: str, sources: list[str]) -> None:
        rec = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "ts": time.time(),
        }
        self._records.append(rec)
        self._persist()
        self._rebuild_index()

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not self._bm25 or not self._records:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])[:k]
        return [self._records[i] for i, s in ranked if s > 0]

    def load(self) -> None:
        if _LONG_FILE.exists():
            with _LONG_FILE.open(encoding="utf-8") as f:
                self._records = [json.loads(line) for line in f if line.strip()]
        self._rebuild_index()
        logger.info("长期记忆加载: %d 条历史问答", len(self._records))

    def _persist(self) -> None:
        MEMORY_DIR.mkdir(parents=True, exist_ok=True)
        with _LONG_FILE.open("w", encoding="utf-8") as f:
            for r in self._records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _rebuild_index(self) -> None:
        if not self._records:
            self._bm25 = None
            return
        corpus = [tokenize(r["question"] + " " + r["answer"]) for r in self._records]
        self._bm25 = BM25Okapi(corpus)

    def __len__(self) -> int:
        return len(self._records)
