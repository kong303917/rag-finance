"""短期记忆：Redis 承载当前会话近 N 轮上下文（Memory List）。

未启动 Redis 时自动降级为进程内 dict 兜底，保证轻量化单机可用。
采用 LRU（list trim）淘汰过期对话。
"""
from __future__ import annotations

import json
import time
from collections import deque
from typing import Any

from ..config import get_settings
from ..logger import get_logger

logger = get_logger("case_rag.memory.short")

_MAX_TURNS = 10
_TTL_SECONDS = 3600


class ShortTermMemory:
    def __init__(self, max_turns: int = _MAX_TURNS, ttl: int = _TTL_SECONDS) -> None:
        self.max_turns = max_turns
        self.ttl = ttl
        self._redis: Any = None
        self._fallback: dict[str, deque[dict]] = {}
        try:
            import redis

            self._redis = redis.Redis.from_url(get_settings().redis_url, decode_responses=True)
            self._redis.ping()
            logger.info("短期记忆：Redis 已连接")
        except Exception as exc:  # noqa: BLE001
            logger.warning("短期记忆：Redis 不可用，降级为进程内兜底: %s", exc)
            self._redis = None

    def _key(self, session_id: str) -> str:
        return f"case_rag:session:{session_id}"

    def add(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[str] | None = None,
    ) -> None:
        entry = {"role": role, "content": content, "sources": sources or [], "ts": time.time()}
        if self._redis is not None:
            key = self._key(session_id)
            self._redis.rpush(key, json.dumps(entry, ensure_ascii=False))
            # LRU 淘汰：仅保留最近 max_turns 条
            self._redis.ltrim(key, -self.max_turns, -1)
            self._redis.expire(key, self.ttl)
        else:
            buf = self._fallback.setdefault(session_id, deque(maxlen=self.max_turns))
            buf.append(entry)

    def get_context(self, session_id: str) -> list[dict]:
        if self._redis is not None:
            raw = self._redis.lrange(self._key(session_id), 0, -1)
            return [json.loads(x) for x in raw]
        return list(self._fallback.get(session_id, []))

    def clear(self, session_id: str) -> None:
        if self._redis is not None:
            self._redis.delete(self._key(session_id))
        else:
            self._fallback.pop(session_id, None)
