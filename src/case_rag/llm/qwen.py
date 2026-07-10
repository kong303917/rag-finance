"""大模型客户端：Qwen（DashScope OpenAI 兼容协议）。

- 问句改写：结合多轮历史生成独立检索问句，解决上下文指代断裂
- 答案生成：基于检索片段 + 历史上下文的金融领域问答
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config import get_settings
from ..logger import get_logger

logger = get_logger("case_rag.qwen")

_REWRITE_SYS = (
    "你是金融领域问句改写助手。根据多轮对话历史，将用户最新问题改写为一个独立、完整、"
    "可被检索引擎理解的查询语句。仅输出改写后的问句，不要解释、不要加引号。"
)

_ANSWER_SYS = (
    "你是金融垂直领域的专业问答助手。请严格基于给定的【参考资料】作答，"
    "遵守以下要求：\n"
    "1. 若资料足以回答，给出准确、专业、结构化的答案，并在关键信息后用 [来源N] 标注引用；\n"
    "2. 若资料不足以回答，明确说明『现有知识库未覆盖该问题』，不得编造；\n"
    "3. 涉及金融专有名词、条款、数据时务必严谨，避免幻觉；\n"
    "4. 回答语言简洁，使用中文。"
)


class QwenClient:
    def __init__(self) -> None:
        s = get_settings()
        self._llm = ChatOpenAI(
            model=s.openai_default_model,
            api_key=s.openai_api_key,
            base_url=s.openai_base_url,
            temperature=0.2,
        )

    def rewrite_query(self, query: str, history: list[dict]) -> str:
        if not history:
            return query
        msgs: list = [SystemMessage(content=_REWRITE_SYS)]
        for h in history[-6:]:
            msgs.append(HumanMessage(content=h["content"]) if h["role"] == "user" else AIMessage(content=h["content"]))
        msgs.append(HumanMessage(content=f"请改写最新问题：{query}"))
        try:
            resp = self._llm.invoke(msgs)
            rewritten = resp.content.strip() if isinstance(resp.content, str) else str(resp.content).strip()
            logger.info("问句改写: %r -> %r", query, rewritten)
            return rewritten or query
        except Exception as exc:  # noqa: BLE001
            logger.warning("问句改写失败，使用原问句: %s", exc)
            return query

    def generate_answer(self, question: str, context: str, history: list[dict]) -> str:
        user_content = f"【参考资料】\n{context}\n\n【用户问题】\n{question}"
        msgs: list = [SystemMessage(content=_ANSWER_SYS)]
        for h in history[-6:]:
            msgs.append(HumanMessage(content=h["content"]) if h["role"] == "user" else AIMessage(content=h["content"]))
        msgs.append(HumanMessage(content=user_content))
        resp = self._llm.invoke(msgs)
        return resp.content.strip() if isinstance(resp.content, str) else str(resp.content).strip()
