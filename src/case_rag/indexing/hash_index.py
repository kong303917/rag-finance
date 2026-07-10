"""文件级哈希索引（轻量化方案核心：替代向量索引）。

- 内容哈希去重（同一片段不重复入库）
- 关键词倒排索引：关键词 -> 命中的 chunk_id 列表
- 查询时通过关键词哈希匹配快速锁定候选片段
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..models import Chunk


class HashIndex:
    def __init__(self) -> None:
        self._content_hash_to_id: dict[str, str] = {}
        self._keyword_to_ids: dict[str, list[str]] = defaultdict(list)

    def build(self, chunks: list[Chunk]) -> int:
        added = 0
        for c in chunks:
            if c.chunk_hash in self._content_hash_to_id:
                continue  # 内容去重
            self._content_hash_to_id[c.chunk_hash] = c.id
            for kw in c.keywords:
                if c.id not in self._keyword_to_ids[kw]:
                    self._keyword_to_ids[kw].append(c.id)
            added += 1
        return added

    def has(self, chunk: Chunk) -> bool:
        return chunk.chunk_hash in self._content_hash_to_id

    def lookup(self, keywords: list[str]) -> dict[str, int]:
        """关键词命中统计 -> {chunk_id: 命中关键词数}。"""
        hits: dict[str, int] = defaultdict(int)
        for kw in keywords:
            for cid in self._keyword_to_ids.get(kw, []):
                hits[cid] += 1
        return dict(hits)

    def candidates(self, keywords: list[str], limit: int = 200) -> list[str]:
        hits = self.lookup(keywords)
        return [cid for cid, _ in sorted(hits.items(), key=lambda x: -x[1])][:limit]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "content_hash_to_id": self._content_hash_to_id,
                    "keyword_to_ids": self._keyword_to_ids,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self._content_hash_to_id = data.get("content_hash_to_id", {})
        self._keyword_to_ids = defaultdict(list, {k: v for k, v in data.get("keyword_to_ids", {}).items()})

    def __len__(self) -> int:
        return len(self._content_hash_to_id)
