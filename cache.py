"""Response Cache — zero-latency read path (Phase 22 / v5.0.0).

A thin SQLite-backed cache that maps a canonical hash of an incoming LLM
request to a previously observed assistant response. The ``llm_request``
middleware consults this cache *before* any routing, provider lookup, or
LLM call: on a hit it short-circuits and returns the cached response,
achieving zero-latency answers for repeated identical prompts.

This module implements the READ path only. The write path (persisting a
fresh response after a successful provider call) is wired in a later phase;
``put_response`` already exists so that phase is a one-liner.

Design notes
------------
* The cache key is a SHA-256 of the *canonical* request payload. We hash the
  ``messages`` list (canonical JSON) and, as a secondary key, the text of the
  last user message, so that two requests that differ only in irrelevant
  metadata (e.g. a new ``request_id``) still collide to the same cache entry.
* Storage is a single SQLite table keyed by the hash. Each row carries the
  cached response (opaque JSON blob) plus a created timestamp for TTL/eviction
  (eviction policy tuned in a later phase; we keep a simple TTL field now).
* The cache is opt-out via the ``HERMES_ROUTING_CACHE_DISABLED`` env var so
  tests and emergency disable don't need code changes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from typing import Any

log = logging.getLogger("hermes.routing.cache")

# Default on-disk location. Override with HERMES_ROUTING_CACHE_DB.
_DEFAULT_DB_NAME = "response_cache.db"

# Default TTL for a cached entry, in seconds. Rows older than this are treated
# as misses (best-effort; strict eviction sweep comes in a later phase).
_DEFAULT_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def _cache_db_path() -> str:
    """Resolve the SQLite db path, honouring HERMES_ROUTING_CACHE_DB."""
    path = os.environ.get("HERMES_ROUTING_CACHE_DB")
    if path:
        return path
    # Fall back to the plugin's working directory (cwd at plugin load) so the
    # cache lives next to telemetry.db / circuit_breaker.db unless overridden.
    return _DEFAULT_DB_NAME


def is_cache_disabled() -> bool:
    """True when caching is explicitly disabled via env."""
    return os.environ.get("HERMES_ROUTING_CACHE_DISABLED", "").strip() in (
        "1",
        "true",
        "yes",
        "on",
    )


def hash_request(request: dict[str, Any]) -> str:
    """Compute the canonical cache key for an incoming request.

    Hashes, in order:
      1. The ``messages`` list serialized with sorted/stable keys so equivalent
         conversations collide regardless of dict ordering.
      2. The text of the last user-role message (a stable secondary signal).

    Returns a hex SHA-256 digest. An empty request always yields the same
    (deterministic) hash so it can be cached/de-duped consistently.
    """
    messages = request.get("messages") or []
    try:
        messages_blob = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        # Un-JSON-able messages (rare): fall back to a repr so we still hash.
        messages_blob = repr(messages)

    last_user = ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                # Multimodal content parts -> stringify deterministically.
                content = json.dumps(content, sort_keys=True, ensure_ascii=False)
            last_user = str(content)
            break

    canonical = json.dumps(
        {"messages": messages_blob, "last_user": last_user},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """SQLite-backed response cache (read path + stub write path).

    Instances are cheap and lazily open the connection on first use. All
    operations are best-effort: a storage failure degrades to "cache miss"
    rather than raising into the caller's request path.
    """

    def __init__(self, db_path: str | None = None, ttl_seconds: int | None = None):
        self.db_path = db_path or _cache_db_path()
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else _DEFAULT_TTL_SECONDS
        self._conn: sqlite3.Connection | None = None

    # ── connection management ──────────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection | None:
        if self._conn is not None:
            return self._conn
        try:
            self._conn = sqlite3.connect(self.db_path, timeout=5.0)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    key        TEXT PRIMARY KEY,
                    response   TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    hits       INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.commit()
            return self._conn
        except Exception as exc:  # storage unavailable -> disable cache gracefully
            log.warning(f"[cache] SQLite init failed ({exc}); cache disabled.")
            self._conn = None
            return None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ── read path ───────────────────────────────────────────────────────────
    def get(self, key: str) -> dict[str, Any] | None:
        """Return the cached response dict for ``key`` or None on miss/expiry."""
        if is_cache_disabled():
            return None
        conn = self._connect()
        if conn is None:
            return None
        try:
            cur = conn.execute(
                "SELECT response, created_at FROM response_cache WHERE key = ?",
                (key,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            response_blob, created_at = row
            if (time.time() - float(created_at)) > self.ttl_seconds:
                # Expired: treat as a miss and lazily delete.
                try:
                    conn.execute("DELETE FROM response_cache WHERE key = ?", (key,))
                    conn.commit()
                except Exception:
                    pass
                return None
            # Bump hit counter (best-effort observability).
            try:
                conn.execute(
                    "UPDATE response_cache SET hits = hits + 1 WHERE key = ?", (key,)
                )
                conn.commit()
            except Exception:
                pass
            return json.loads(response_blob)
        except Exception as exc:
            log.debug(f"[cache] get() failed ({exc}); returning miss.")
            return None

    # ── write path (used by a later phase; present now for completeness) ─────
    def put(self, key: str, response: dict[str, Any]) -> bool:
        """Persist ``response`` under ``key``. Returns True on success."""
        if is_cache_disabled():
            return False
        conn = self._connect()
        if conn is None:
            return False
        try:
            blob = json.dumps(response, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO response_cache (key, response, created_at, hits)
                VALUES (?, ?, ?, 0)
                ON CONFLICT(key) DO UPDATE SET
                    response = excluded.response,
                    created_at = excluded.created_at,
                    hits = 0
                """,
                (key, blob, time.time()),
            )
            conn.commit()
            return True
        except Exception as exc:
            log.warning(f"[cache] put() failed ({exc}); response not cached.")
            return False


# Module-level default singleton, mirroring the style of the sync telemetry
# facade in adapter.py (lazy, shared across the request path).
_default_cache: ResponseCache | None = None


def get_cache() -> ResponseCache:
    """Return the shared default ResponseCache, creating it on first use."""
    global _default_cache
    if _default_cache is None:
        _default_cache = ResponseCache()
    return _default_cache
