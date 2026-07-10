"""RAG 链路编排：问句改写 -> 分级记忆上下文 -> 混合检索 -> Rerank -> Qwen 生成 -> 溯源。

全链路通过 LangFuse 追踪检索、重排序、生成各环节耗时与质量。
"""
from __future__ import annotations

import uuid
from dataclasses import asdict

from ..indexing.store import IndexManager
from ..llm.qwen import QwenClient
from ..logger import get_logger
from ..memory.long_term import LongTermMemory
from ..memory.short_term import ShortTermMemory
from ..observability.langfuse import get_tracer, now_ms
from ..retrieval.hybrid import HybridRetriever

logger = get_logger("case_rag.chain")


class RAGChain:
    def __init__(self, store: IndexManager | None = None) -> None:
        self.store = store or IndexManager.load_from_disk()
        self.retriever = HybridRetriever(self.store)
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory()
        self.qwen = QwenClient()
        self.tracer = get_tracer()

    def answer(
        self,
        question: str,
        session_id: str | None = None,
        user_id: str = "anonymous",
    ) -> dict:
        session_id = session_id or str(uuid.uuid4())
        tracer = self.tracer
        trace = tracer.trace(
            name="rag-query",
            user_id=user_id,
            session_id=session_id,
            metadata={"question": question},
        )
        t_start = now_ms()

        # 1. 短期记忆上下文
        history = self.short_term.get_context(session_id)

        # 2. 问句改写（融合多轮历史）
        t = now_ms()
        rewritten = self.qwen.rewrite_query(question, history)
        trace.span(name="query_rewrite", input=question, output=rewritten, metadata={"latency_ms": now_ms() - t})

        # 3. 长期记忆召回（历史优质问答复用）
        lt_hits = self.long_term.search(rewritten, k=2)

        # 4. 混合检索 + Rerank
        t = now_ms()
        results, retr_trace = self.retriever.retrieve(rewritten)
        trace.span(
            name="hybrid_retrieval",
            input=rewritten,
            output={"final": retr_trace.final, "sources": retr_trace.sources},
            metadata=asdict(retr_trace) | {"latency_ms": now_ms() - t},
        )

        # 5. 上下文拼接（带来源标注）
        context, source_map = _build_context(results, lt_hits)

        # 6. Qwen 生成
        t = now_ms()
        answer = self.qwen.generate_answer(rewritten, context, history)
        trace.generation(
            name="qwen_generate",
            model=self.qwen._llm.model_name,
            input=context,
            output=answer,
            metadata={"latency_ms": now_ms() - t, "history_turns": len(history)},
        )

        # 7. 记忆更新
        sources = [r.chunk.source for r in results]
        self.short_term.add(session_id, "user", question)
        self.short_term.add(session_id, "assistant", answer, sources)
        if answer and "未覆盖" not in answer:
            self.long_term.add(question, answer, sources)

        latency = now_ms() - t_start
        trace.update(
            output={"answer": answer, "sources": sources},
            metadata={
                "latency_ms": latency,
                "retrieval": asdict(retr_trace),
                "rewritten": rewritten,
            },
        )
        tracer.flush()

        logger.info("问答完成 session=%s | 耗时 %.0fms | 来源 %s", session_id, latency, sources)
        return {
            "answer": answer,
            "sources": source_map,
            "rewritten_query": rewritten,
            "session_id": session_id,
            "latency_ms": latency,
            "retrieval": asdict(retr_trace),
            "long_term_hits": len(lt_hits),
        }


def _build_context(results, lt_hits) -> tuple[str, list[dict]]:
    parts: list[str] = []
    source_map: list[dict] = []
    idx = 1
    for r in results:
        parts.append(f"[来源{idx}] 来源文件: {r.chunk.source}\n{r.chunk.content}")
        source_map.append(
            {
                "index": idx,
                "source": r.chunk.source,
                "path": r.chunk.path,
                "page": r.chunk.page,
                "score": round(r.score, 4),
                "snippet": r.chunk.content[:120],
            }
        )
        idx += 1
    for h in lt_hits:
        parts.append(f"[历史问答{idx}] 问: {h['question']}\n答: {h['answer']}")
        source_map.append({"index": idx, "source": "long_term_memory", "question": h["question"]})
        idx += 1
    return "\n\n".join(parts), source_map
