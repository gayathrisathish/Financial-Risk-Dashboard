"""Redis client helpers with graceful fallback behavior."""

from __future__ import annotations

import json
import os
from typing import Any

from redis import Redis
from redis.exceptions import RedisError


REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379")


def get_redis_client() -> Redis | None:
    """Create a Redis client or return None if connection fails."""
    try:
        client = Redis.from_url(REDIS_URL, decode_responses=True)
        client.ping()
        return client
    except Exception:
        return None


def get_json(client: Redis | None, key: str) -> Any | None:
    """Read JSON value from Redis; return None on cache miss/failure."""
    if client is None:
        return None
    try:
        value = client.get(key)
        if value is None:
            return None
        return json.loads(value)
    except (RedisError, json.JSONDecodeError, TypeError, ValueError):
        return None


def set_json(client: Redis | None, key: str, value: Any, ttl_seconds: int) -> None:
    """Write JSON value to Redis; ignore failures to keep app resilient."""
    if client is None:
        return
    try:
        payload = json.dumps(value)
        client.setex(key, ttl_seconds, payload)
    except (RedisError, TypeError, ValueError):
        return
