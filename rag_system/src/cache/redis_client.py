"""Redis cache client — singleton, TTL, history management."""

import json
from typing import Optional

import redis
from loguru import logger

from src.config import get_config


class RedisClient:
    """Singleton Redis client for caching answers and conversation history."""

    _instance: Optional["RedisClient"] = None

    def __init__(self) -> None:
        if RedisClient._instance is not None:
            return
        config = get_config()
        self._ttl = config.REDIS_TTL_SECONDS
        self._available = False
        try:
            self._client = redis.Redis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                password=config.REDIS_PASSWORD,
                db=config.REDIS_DB,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
            self._client.ping()
            self._available = True
            RedisClient._instance = self
            logger.info(f"Redis connected: {config.REDIS_HOST}:{config.REDIS_PORT}")
        except Exception as e:
            self._client = None
            RedisClient._instance = self
            logger.warning(f"Redis unavailable ({config.REDIS_HOST}:{config.REDIS_PORT}): {e}")

    def __new__(cls) -> "RedisClient":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance

    @classmethod
    def get_instance(cls) -> "RedisClient":
        return cls()

    # ------------------------------------------------------------------
    # Answer cache
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._available

    def set(self, key: str, value: str, ttl: Optional[int] = None) -> bool:
        """Cache an answer with TTL."""
        if not self._available:
            return False
        try:
            return bool(self._client.set(key, value, ex=ttl or self._ttl))
        except Exception:
            return False

    def get(self, key: str) -> Optional[str]:
        """Retrieve cached answer. Returns None if missing."""
        if not self._available:
            return None
        try:
            return self._client.get(key)
        except Exception:
            return None

    def delete(self, key: str) -> bool:
        if not self._available:
            return False
        try:
            return bool(self._client.delete(key))
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Conversation history (list per section_id:user_id)
    # ------------------------------------------------------------------

    def push_history(
        self,
        section_id: str,
        user_id: str,
        query: str,
        answer: str,
        max_len: int = 20,
    ) -> None:
        """Append a Q&A pair to the user's conversation history."""
        if not self._available:
            return
        try:
            history_key = f"history:{section_id}:{user_id}"
            entry = json.dumps({"q": query, "a": answer}, ensure_ascii=False)
            self._client.rpush(history_key, entry)
            self._client.ltrim(history_key, -max_len, -1)
            self._client.expire(history_key, self._ttl)
        except Exception:
            pass

    def get_history(self, section_id: str, user_id: str) -> list[str]:
        """Retrieve conversation history as list of Q&A strings."""
        if not self._available:
            return []
        try:
            history_key = f"history:{section_id}:{user_id}"
            items = self._client.lrange(history_key, 0, -1)
            history = []
            for item in items:
                try:
                    entry = json.loads(item)
                    history.append(f"Q: {entry.get('q', '')}\nA: {entry.get('a', '')}")
                except json.JSONDecodeError:
                    history.append(item)
            return history
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Ping
    # ------------------------------------------------------------------

    def ping(self) -> bool:
        try:
            return self._client.ping()
        except Exception:
            return False
