"""文件级向量检索（轻量化：numpy 持久化，无向量数据库）。

Embedding 经 DashScope 生成后以 .npy 落盘，检索时余弦相似度全量计算，
适配 1000 篇以内文档的中小规模场景。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..llm.embeddings import EmbeddingClient
from ..logger import get_logger
from ..models import Chunk

logger = get_logger("case_rag.vector")


class VectorIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vectors: np.ndarray | None = None  # (N, dim) float32, L2 归一化
        self._embedder = EmbeddingClient()

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            self._ids, self._vectors = [], None
            return
        self._ids = [c.id for c in chunks]
        logger.info("生成 Embedding: %d 个片段 ...", len(chunks))
        vecs = self._embedder.embed([c.content for c in chunks])
        arr = np.asarray(vecs, dtype=np.float32)
        self._vectors = _normalize(arr)

    def append(self, chunks: list[Chunk]) -> None:
        """增量追加：仅对新片段生成向量并拼接到现有矩阵。"""
        if not chunks:
            return
        new_ids = [c.id for c in chunks]
        vecs = self._embedder.embed([c.content for c in chunks])
        new_arr = _normalize(np.asarray(vecs, dtype=np.float32))
        if self._vectors is None or len(self._ids) == 0:
            self._ids = new_ids
            self._vectors = new_arr
        else:
            self._ids.extend(new_ids)
            self._vectors = np.vstack([self._vectors, new_arr])

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        if self._vectors is None or len(self._ids) == 0:
            return []
        q = _normalize(np.asarray(self._embedder.embed_one(query), dtype=np.float32).reshape(1, -1))
        sims = (self._vectors @ q.reshape(-1)).ravel()  # 已归一化，内积即余弦
        k = min(k, len(self._ids))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(self._ids[i], float(sims[i])) for i in idx]

    def save(self, vec_path: Path, ids_path: Path) -> None:
        if self._vectors is not None:
            np.save(vec_path, self._vectors)
        ids_path.write_text(json.dumps(self._ids), encoding="utf-8")

    def load(self, vec_path: Path, ids_path: Path) -> None:
        if ids_path.exists():
            self._ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if vec_path.exists() and self._ids:
            self._vectors = np.load(vec_path)
        else:
            self._vectors = None

    def __len__(self) -> int:
        return len(self._ids)


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms
