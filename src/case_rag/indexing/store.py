"""索引管理器：统一管理切片存储 + 哈希索引 + BM25 + 文件向量。

轻量化方案的数据底座：所有索引以文件落盘于 data/index，无需 ES / 向量库。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import INDEX_DIR
from ..logger import get_logger
from ..models import Chunk
from .bm25_index import BM25Index
from .hash_index import HashIndex
from .vector_index import VectorIndex

logger = get_logger("case_rag.store")

CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"
HASH_FILE = INDEX_DIR / "hash_index.json"
BM25_FILE = INDEX_DIR / "bm25.pkl"
VEC_FILE = INDEX_DIR / "vectors.npy"
VEC_IDS_FILE = INDEX_DIR / "vector_ids.json"


class IndexManager:
    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.hash_index = HashIndex()
        self.bm25_index = BM25Index()
        self.vector_index = VectorIndex()

    # ---- 构建 ----
    def add_chunks(self, new_chunks: list[Chunk]) -> int:
        accepted: list[Chunk] = [c for c in new_chunks if not self.hash_index.has(c)]
        if not accepted:
            logger.info("无新增片段（已去重）")
            return 0
        for c in accepted:
            self.chunks[c.id] = c
        self.hash_index.build(accepted)                 # 增量（自带去重）
        self.vector_index.append(accepted)              # 增量向量
        self.bm25_index.build(list(self.chunks.values()))  # 全量重建（无 API，成本低）
        self.save()
        logger.info("入库完成：新增 %d 片段，总计 %d", len(accepted), len(self.chunks))
        return len(accepted)

    def build(self, chunks: list[Chunk]) -> int:
        self.chunks = {}
        self.hash_index = HashIndex()
        self.vector_index = VectorIndex()
        self.bm25_index = BM25Index()
        return self.add_chunks(chunks)

    # ---- 查询 ----
    def get(self, chunk_id: str) -> Chunk | None:
        return self.chunks.get(chunk_id)

    def get_many(self, ids: list[str]) -> list[Chunk]:
        return [self.chunks[i] for i in ids if i in self.chunks]

    @property
    def size(self) -> int:
        return len(self.chunks)

    # ---- 持久化 ----
    def save(self) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        with CHUNKS_FILE.open("w", encoding="utf-8") as f:
            for c in self.chunks.values():
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self.hash_index.save(HASH_FILE)
        self.bm25_index.save(BM25_FILE)
        self.vector_index.save(VEC_FILE, VEC_IDS_FILE)

    def load(self) -> None:
        if CHUNKS_FILE.exists():
            with CHUNKS_FILE.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        c = Chunk.from_dict(json.loads(line))
                        self.chunks[c.id] = c
        self.hash_index.load(HASH_FILE)
        self.bm25_index.load(BM25_FILE)
        self.vector_index.load(VEC_FILE, VEC_IDS_FILE)
        logger.info("索引加载完成：共 %d 片段", len(self.chunks))

    @classmethod
    def load_from_disk(cls) -> "IndexManager":
        mgr = cls()
        mgr.load()
        return mgr
