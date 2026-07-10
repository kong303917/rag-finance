"""LangFuse 全链路可观测封装。

防御性实现：缺少 key / 网络异常 / SDK 版本差异均不会阻断主流程，
仅在内部记录失败，主链路降级为 no-op 追踪。
"""
from __future__ import annotations

import os
import time
import uuid
from typing import Any

from ..config import get_settings
from ..logger import get_logger

logger = get_logger("case_rag.langfuse")


class _NoopSpan:
    """无 LangFuse 时的空 span，保证调用链不报错。"""

    def generation(self, *args: Any, **kwargs: Any) -> "_NoopSpan":
        return self

    def span(self, *args: Any, **kwargs: Any) -> "_NoopSpan":
        return self

    def update(self, *args: Any, **kwargs: Any) -> "_NoopSpan":
        return self

    def end(self, *args: Any, **kwargs: Any) -> None:
        return None


class _Trace:
    """对 LangFuse trace 的薄封装，所有调用容错。"""

    def __init__(self, client: Any, trace_id: str, handle: Any) -> None:
        self._client = client
        self.id = trace_id
        self._handle = handle

    def _safe(self, method: str, *args: Any, **kwargs: Any) -> Any:
        try:
            fn = getattr(self._handle, method)
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.debug("langfuse %s failed: %s", method, exc)
            return _NoopSpan()

    def generation(self, **kwargs: Any) -> Any:
        return self._safe("generation", **kwargs)

    def span(self, **kwargs: Any) -> Any:
        return self._safe("span", **kwargs)

    def update(self, **kwargs: Any) -> Any:
        return self._safe("update", **kwargs)

    def end(self, **kwargs: Any) -> None:
        self.update(**kwargs)


class LangFuseTracer:
    """单例追踪器。"""

    def __init__(self) -> None:
        self._client: Any = None
        self._enabled = False
        try:
            settings = get_settings()
            if settings.langfuse_secret_key and settings.langfuse_public_key:
                os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
                os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
                os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_base_url)
                from langfuse import Langfuse  # type: ignore

                self._client = Langfuse()
                self._enabled = True
                logger.info("LangFuse 已启用: %s", settings.langfuse_base_url)
            else:
                logger.info("LangFuse 未配置 key，追踪降级为 no-op")
        except Exception as exc:  # noqa: BLE001
            logger.warning("LangFuse 初始化失败，降级为 no-op: %s", exc)
            self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def trace(
        self,
        name: str = "rag-query",
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict | None = None,
    ) -> _Trace:
        trace_id = str(uuid.uuid4())
        if not self._enabled or self._client is None:
            return _Trace(None, trace_id, _NoopSpan())
        try:
            handle = self._client.trace(
                id=trace_id,
                name=name,
                user_id=user_id,
                session_id=session_id,
                metadata=metadata or {},
            )
            return _Trace(self._client, trace_id, handle)
        except Exception as exc:  # noqa: BLE001
            logger.debug("langfuse trace failed: %s", exc)
            return _Trace(None, trace_id, _NoopSpan())

    def flush(self) -> None:
        if self._enabled and self._client is not None:
            try:
                self._client.flush()
            except Exception as exc:  # noqa: BLE001
                logger.debug("langfuse flush failed: %s", exc)


_tracer: LangFuseTracer | None = None


def get_tracer() -> LangFuseTracer:
    global _tracer
    if _tracer is None:
        _tracer = LangFuseTracer()
    return _tracer


def now_ms() -> float:
    return time.time() * 1000
