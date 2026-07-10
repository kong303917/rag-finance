"""文档解析与语义切片（DocParser）。

- 支持 PDF / TXT / Markdown
- 清洗冗余页眉页脚、空白、连字符换行
- 按语义边界（句子/段落）智能切片
- jieba 提取关键词标签
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import jieba.analyse
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import get_settings
from ..logger import get_logger
from ..models import Chunk

logger = get_logger("case_rag.parser")

_SUPPORTED_EXT = {".pdf", ".txt", ".md", ".markdown"}

# 中文/英文句子边界切分
_SENT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ", " "]


class DocParser:
    def __init__(self) -> None:
        s = get_settings()
        self.chunk_size = s.chunk_size
        self.chunk_overlap = s.chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=_SENT_SEPARATORS,
            keep_separator=True,
        )
        jieba.setLogLevel(20)  # 静默 jieba 初始化日志

    # ---- 文档加载 ----
    def load(self, file_path: Path) -> list[Document]:
        ext = file_path.suffix.lower()
        if ext not in _SUPPORTED_EXT:
            raise ValueError(f"暂不支持的文件类型: {ext}")
        if ext == ".pdf":
            return self._load_pdf(file_path)
        return self._load_text(file_path)

    def _load_pdf(self, file_path: Path) -> list[Document]:
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(str(file_path))
        return loader.load()

    def _load_text(self, file_path: Path) -> list[Document]:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=text, metadata={"source": str(file_path), "page": 0})]

    # ---- 清洗 ----
    @staticmethod
    def clean(text: str) -> str:
        text = re.sub(r"-{2,}", " ", text)             # 分隔线
        text = re.sub(r"页\s*\d+\s*/\s*\d+", " ", text) # 页码 "页 1/10"
        text = re.sub(r"^\s*\d+\s*$", " ", text, flags=re.MULTILINE)  # 独立行页码
        text = re.sub(r"\n{3,}", "\n\n", text)          # 多空行收敛
        text = re.sub(r"[ \t]+", " ", text)             # 连续空白
        text = re.sub(r"-\n", "", text)                 # 英文连字符换行
        return text.strip()

    # ---- 关键词 ----
    @staticmethod
    def extract_keywords(text: str, topk: int = 8) -> list[str]:
        kws = jieba.analyse.extract_tags(text, topK=topk)
        return [k for k in kws if len(k) > 1]

    # ---- 切片 ----
    def parse(self, file_path: Path) -> list[Chunk]:
        file_path = Path(file_path)
        docs = self.load(file_path)
        chunks: list[Chunk] = []
        for doc in docs:
            content = self.clean(doc.page_content)
            if not content:
                continue
            for piece in self._splitter.split_text(content):
                piece = piece.strip()
                if len(piece) < 10:
                    continue
                page = doc.metadata.get("page")
                chunks.append(
                    Chunk(
                        content=piece,
                        source=file_path.name,
                        path=str(file_path),
                        page=page,
                        keywords=self.extract_keywords(piece),
                    )
                )
        logger.info("解析完成: %s -> %d 个片段", file_path.name, len(chunks))
        return chunks

    def parse_many(self, paths: list[Path]) -> Iterator[Chunk]:
        for p in paths:
            try:
                yield from self.parse(p)
            except Exception as exc:  # noqa: BLE001
                logger.warning("解析失败 %s: %s", p, exc)
