"""系统数据模型。"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """标准化文档片段。"""

    content: str
    source: str
    path: str
    page: int | None = None
    keywords: list[str] = field(default_factory=list)
    chunk_hash: str = ""
    id: str = ""

    def __post_init__(self) -> None:
        if not self.chunk_hash:
            object.__setattr__(self, "chunk_hash", _sha(self.content))
        if not self.id:
            object.__setattr__(self, "id", self.chunk_hash[:16])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(
            content=d["content"],
            source=d["source"],
            path=d["path"],
            page=d.get("page"),
            keywords=d.get("keywords", []),
            chunk_hash=d.get("chunk_hash", ""),
            id=d.get("id", ""),
        )


@dataclass
class RetrievalResult:
    """单条检索结果。"""

    chunk: Chunk
    score: float
    source_path: str = ""
    rank: int = 0


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
