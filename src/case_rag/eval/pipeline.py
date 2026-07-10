"""自动化评估流水线：Golden Dataset -> 跑全链路 -> 指标统计 -> LangFuse 上报。

指标：Hit Rate@5、MRR、答案准确率（LLM 裁判）、幻觉率、平均响应延迟。
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..chain.rag_chain import RAGChain
from ..config import PROJECT_ROOT, get_settings
from ..logger import get_logger
from ..observability.langfuse import get_tracer
from .metrics import hallucination_flag, retrieval_metrics

logger = get_logger("case_rag.eval")

_JUDGE_SYS = (
    "你是金融问答评估裁判。比较【学生答案】与【参考答案】，就事实一致性打分 0-10："
    "10=完全一致且准确，5=部分正确，0=错误或严重遗漏。仅输出一个整数。"
)


class EvalPipeline:
    def __init__(self, chain: RAGChain | None = None, golden_path: Path | None = None) -> None:
        self.chain = chain or RAGChain()
        self.golden_path = golden_path or PROJECT_ROOT / "golden_dataset.json"
        s = get_settings()
        self._judge = ChatOpenAI(
            model=s.openai_default_model,
            api_key=s.openai_api_key,
            base_url=s.openai_base_url,
            temperature=0.0,
        )
        self.tracer = get_tracer()

    def load_dataset(self) -> list[dict]:
        if not self.golden_path.exists():
            logger.warning("Golden dataset 不存在: %s", self.golden_path)
            return []
        return json.loads(self.golden_path.read_text(encoding="utf-8"))

    def _judge_accuracy(self, answer: str, reference: str) -> float:
        if not reference:
            return 1.0
        try:
            resp = self._judge.invoke([
                SystemMessage(content=_JUDGE_SYS),
                HumanMessage(content=f"【参考答案】\n{reference}\n\n【学生答案】\n{answer}"),
            ])
            score = int("".join(c for c in str(resp.content) if c.isdigit())[:2] or 0)
            return min(score, 10) / 10.0
        except Exception as exc:  # noqa: BLE001
            logger.warning("裁判打分失败: %s", exc)
            return 0.0

    def run(self, sample_limit: int | None = None) -> dict:
        dataset = self.load_dataset()
        if sample_limit:
            dataset = dataset[:sample_limit]
        if not dataset:
            return {"error": "empty dataset"}

        eval_trace = self.tracer.trace(name="rag-eval-run", metadata={"size": len(dataset)})

        hit_rates, mrrs, accs, hallucs, latencies = [], [], [], [], []
        per_item: list[dict] = []

        for i, item in enumerate(dataset):
            question = item["question"]
            try:
                result = self.chain.answer(question, session_id=f"eval-{i}")
            except Exception as exc:  # noqa: BLE001
                logger.error("评估项 %s 失败: %s", item.get("id"), exc)
                continue

            sources = [s["source"] for s in result["sources"] if s.get("source") and s["source"] != "long_term_memory"]
            m = retrieval_metrics(sources, item.get("relevant_sources", []), k=5)
            acc = self._judge_accuracy(result["answer"], item.get("reference_answer", ""))
            halluc = hallucination_flag(result["answer"], has_retrieval=bool(sources))

            hit_rates.append(m.hit_rate)
            mrrs.append(m.mrr)
            accs.append(acc)
            hallucs.append(1.0 if halluc else 0.0)
            latencies.append(result["latency_ms"])

            row = {
                "id": item.get("id"),
                "question": question,
                "hit_rate": m.hit_rate,
                "mrr": m.mrr,
                "accuracy": round(acc, 2),
                "hallucination": halluc,
                "latency_ms": round(result["latency_ms"]),
                "sources": sources,
            }
            per_item.append(row)
            eval_trace.span(name=f"eval-item-{item.get('id', i)}", input=question, output=row)
            logger.info("[%s] hit=%.0f mrr=%.2f acc=%.2f halluc=%s", item.get("id"), m.hit_rate, m.mrr, acc, halluc)

        summary = {
            "size": len(per_item),
            "hit_rate": round(mean(hit_rates), 4) if hit_rates else 0,
            "mrr": round(mean(mrrs), 4) if mrrs else 0,
            "accuracy": round(mean(accs), 4) if accs else 0,
            "hallucination_rate": round(mean(hallucs), 4) if hallucs else 0,
            "avg_latency_ms": round(mean(latencies), 1) if latencies else 0,
            "items": per_item,
        }
        eval_trace.update(output=summary, metadata={"summary": {k: v for k, v in summary.items() if k != "items"}})
        self.tracer.flush()
        logger.info("评估汇总: %s", {k: v for k, v in summary.items() if k != "items"})
        return summary
