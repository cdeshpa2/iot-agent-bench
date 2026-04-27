"""Disk-backed cache for LLM responses.

Keyed by a hash of (model, messages, tools, temperature). Caching is critical
for two reasons:
  1. We can re-run the evaluator without re-paying API costs
  2. During development, mock and real backends share the cache miss/hit logic
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import diskcache

from iot_agent_bench.config import CACHE


_cache_singleton: diskcache.Cache | None = None


def get_cache() -> diskcache.Cache:
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = diskcache.Cache(str(CACHE / "llm_responses"),
                                              size_limit=10 * 2**30)  # 10 GB
    return _cache_singleton


def cache_key(model: str, messages: list[dict], tools: list[dict] | None,
                temperature: float) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools or [],
        "temperature": temperature,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def get(model: str, messages: list[dict], tools: list[dict] | None,
         temperature: float) -> dict[str, Any] | None:
    return get_cache().get(cache_key(model, messages, tools, temperature))


def put(model: str, messages: list[dict], tools: list[dict] | None,
         temperature: float, response: dict[str, Any]) -> None:
    get_cache().set(cache_key(model, messages, tools, temperature), response)


def stats() -> dict[str, int]:
    c = get_cache()
    return {"size": len(c), "volume_bytes": c.volume()}
