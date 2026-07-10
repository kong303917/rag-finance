"""命令行：文档入库。

用法:
  uv run case-rag-ingest <文件或目录>
  uv run case-rag-ingest data/uploads
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..indexing.store import IndexManager
from ..logger import get_logger
from ..parsing.doc_parser import DocParser

logger = get_logger("case_rag.cli.ingest")

_SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


def main() -> None:
    parser = argparse.ArgumentParser(description="文档解析与入库")
    parser.add_argument("path", help="待入库的文件或目录")
    args = parser.parse_args()

    src = Path(args.path)
    if src.is_dir():
        files = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED]
    elif src.is_file():
        files = [src]
    else:
        logger.error("路径不存在: %s", src)
        sys.exit(1)

    if not files:
        logger.error("未找到可入库的文档（支持 %s）", _SUPPORTED)
        sys.exit(1)

    doc_parser = DocParser()
    store = IndexManager.load_from_disk()
    chunks = list(doc_parser.parse_many(files))
    added = store.add_chunks(chunks)
    print(f"入库完成：文件 {len(files)} 个，新增片段 {added} 个，索引总计 {store.size} 个片段")


if __name__ == "__main__":
    main()
