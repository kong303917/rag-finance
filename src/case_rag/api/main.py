"""FastAPI 接入层。

端点：
  GET  /health        健康检查 / 索引规模
  POST /upload        上传文档并自动解析入库
  POST /ingest        批量入库 data/uploads 目录
  POST /chat          智能问答（多轮）
  POST /eval          触发自动化评估流水线
  GET  /sources       已入库文档来源列表
"""
from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from ..chain.rag_chain import RAGChain
from ..config import UPLOADS_DIR
from ..eval.pipeline import EvalPipeline
from ..logger import get_logger
from ..parsing.doc_parser import DocParser

logger = get_logger("case_rag.api")

app = FastAPI(title="企业级混合检索 RAG 系统（金融垂直领域·轻量化）", version="0.1.0")

_chain: RAGChain | None = None
_parser: DocParser | None = None


def _get_chain() -> RAGChain:
    global _chain
    if _chain is None:
        _chain = RAGChain()
    return _chain


def _get_parser() -> DocParser:
    global _parser
    if _parser is None:
        _parser = DocParser()
    return _parser


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None
    user_id: str = "anonymous"


@app.get("/health")
def health() -> dict:
    store = _get_chain().store
    return {"status": "ok", "index_size": store.size, "langfuse": get_tracer_enabled()}


def get_tracer_enabled() -> bool:
    from ..observability.langfuse import get_tracer

    return get_tracer().enabled


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)) -> dict:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for f in files:
        dest = UPLOADS_DIR / f.filename
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(dest)
    added = _ingest(saved)
    return {"saved": [p.name for p in saved], "chunks_added": added, "total": _get_chain().store.size}


@app.post("/ingest")
def ingest_dir() -> dict:
    paths = [p for p in UPLOADS_DIR.iterdir() if p.is_file() and not p.name.startswith(".")]
    added = _ingest(paths)
    return {"files": [p.name for p in paths], "chunks_added": added, "total": _get_chain().store.size}


def _ingest(paths: list[Path]) -> int:
    parser = _get_parser()
    chain = _get_chain()
    chunks = list(parser.parse_many(paths))
    if not chunks:
        return 0
    return chain.store.add_chunks(chunks)


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")
    return _get_chain().answer(req.question, session_id=req.session_id, user_id=req.user_id)


@app.get("/sources")
def sources() -> dict:
    store = _get_chain().store
    counts: dict[str, int] = {}
    for c in store.chunks.values():
        counts[c.source] = counts.get(c.source, 0) + 1
    return {"sources": [{"source": k, "chunks": v} for k, v in counts.items()], "total_chunks": store.size}


@app.post("/eval")
def run_eval(sample_limit: int | None = None) -> dict:
    pipeline = EvalPipeline(chain=_get_chain())
    return pipeline.run(sample_limit=sample_limit)


def run() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    run()
