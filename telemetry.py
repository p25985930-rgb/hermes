"""
hermes_routing/telemetry.py — SQLite-backed telemetry with async batching.
WAL mode for concurrent access, retention policies, feedback support.
"""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .models import Policy, Route, TelemetryConfig, TelemetryRecord

log = logging.getLogger("hermes.routing.telemetry")


@dataclass
class TelemetryQuery:
    """Query parameters for telemetry retrieval."""
    route: Route | None = None
    provider: str | None = None
    model: str | None = None
    success: bool | None = None
    start_time: float | None = None
    end_time: float | None = None
    limit: int = 100
    offset: int = 0


@dataclass
class TelemetryStats:
    """Aggregated telemetry statistics."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    avg_latency_ms: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    by_provider: dict[str, dict] = field(default_factory=dict)
    by_route: dict[str, dict] = field(default_factory=dict)
    by_model: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        if self.by_provider is None:
            self.by_provider = {}
        if self.by_route is None:
            self.by_route = {}
        if self.by_model is None:
            self.by_model = {}


class TelemetryStore:
    """
    Async SQLite-backed telemetry store with WAL mode.
    Batches writes for performance, supports feedback for future Bayesian learning.
    """

    def __init__(self, config: TelemetryConfig):
        self.config = config
        self.db_path = Path(config.db_path)
        self._batch: list[TelemetryRecord] = []
        self._batch_lock = asyncio.Lock()
        self._flush_task: asyncio.Task | None = None
        self._running = False
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database with WAL mode."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS telemetry (
                    id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    route TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    success INTEGER NOT NULL,
                    error TEXT,
                    policy TEXT NOT NULL,
                    hedge_triggered INTEGER NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    circuit_open INTEGER NOT NULL,
                    hedge_winner TEXT,
                    metadata TEXT,
                    feedback_rating INTEGER,
                    feedback_notes TEXT,
                    created_at REAL NOT NULL
                )
            """)
            # v4.3.0: hedge winner dimension. Idempotent ALTER (no-op on fresh DB).
            try:
                conn.execute(
                    "ALTER TABLE telemetry ADD COLUMN hedge_winner TEXT"
                )
            except sqlite3.OperationalError:
                # column already exists
                pass
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_route ON telemetry(route)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_provider ON telemetry(provider)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_model ON telemetry(model)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_telemetry_success ON telemetry(success)
            """)

    @contextmanager
    def _db(self):
        """Database connection context manager."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _record_to_row(self, record: TelemetryRecord) -> tuple:
        """Convert TelemetryRecord to database row."""
        import json
        return (
            record.id,
            record.timestamp,
            record.route.value,
            record.provider,
            record.model,
            record.latency_ms,
            record.tokens_in,
            record.tokens_out,
            record.cost_usd,
            1 if record.success else 0,
            record.error,
            record.policy.value,
            1 if record.hedge_triggered else 0,
            1 if record.fallback_used else 0,
            1 if record.circuit_open else 0,
            json.dumps(record.metadata) if record.metadata else None,
            record.feedback_rating,
            record.feedback_notes,
            time.time(),
        )

    def _row_to_record(self, row: sqlite3.Row) -> TelemetryRecord:
        """Convert database row to TelemetryRecord."""
        import json
        return TelemetryRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            route=Route(row["route"]),
            provider=row["provider"],
            model=row["model"],
            latency_ms=row["latency_ms"],
            tokens_in=row["tokens_in"],
            tokens_out=row["tokens_out"],
            cost_usd=row["cost_usd"],
            success=bool(row["success"]),
            error=row["error"],
            policy=Policy(row["policy"]),
            hedge_triggered=bool(row["hedge_triggered"]),
            fallback_used=bool(row["fallback_used"]),
            circuit_open=bool(row["circuit_open"]),
            metadata=json.loads(row["metadata"]) if row["metadata"] else None,
            feedback_rating=row["feedback_rating"],
            feedback_notes=row["feedback_notes"],
        )

    async def record_hedge(
        self,
        winner: str,
        name: str = "hedge",
        delay: float = 0.0,
        elapsed: float = 0.0,
    ) -> None:
        """Record the outcome of a hedge race (v4.3.0, async store path).

        Persists which leg won (``winner`` in ``{"primary", "hedge", "none"}``)
        into the shared ``telemetry`` table. Best-effort: write errors are
        swallowed so they can never break the request path.
        """
        import json as _json

        row = (
            str(uuid.uuid4()),
            time.time(),
            "chat",
            name or "hedge",
            "",
            int((elapsed or 0.0) * 1000),
            0,
            0,
            0.0,
            1,
            None,
            "balanced",
            1,  # hedge_triggered
            0,  # fallback_used
            0,  # circuit_open
            winner,
            _json.dumps({"hedge": True, "delay": delay, "elapsed": elapsed}),
            None,
            None,
            time.time(),
        )

        def _write():
            with self._db() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO telemetry (
                        id, timestamp, route, provider, model, latency_ms,
                        tokens_in, tokens_out, cost_usd, success, error,
                        policy, hedge_triggered, fallback_used, circuit_open,
                        hedge_winner, metadata, feedback_rating, feedback_notes,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    row,
                )

        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, _write)
        except Exception as exc:  # pragma: no cover - defensive
            log.debug(f"TelemetryStore.record_hedge failed: {exc!r}")

    async def start(self) -> None:
        """Start background flush task."""
        self._running = True
        self._flush_task = asyncio.create_task(self._flush_loop())
        log.info("Telemetry store started")

    async def stop(self) -> None:
        """Stop background flush task and flush remaining."""
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        await self.flush()
        log.info("Telemetry store stopped")

    async def record(self, record: TelemetryRecord) -> None:
        """Add record to batch for async write."""
        async with self._batch_lock:
            self._batch.append(record)
            if len(self._batch) >= self.config.batch_size:
                await self._flush_batch()

    async def _flush_batch(self) -> None:
        """Flush current batch to database."""
        if not self._batch:
            return

        batch = self._batch
        self._batch = []

        def _write():
            with self._db() as conn:
                conn.executemany("""
                    INSERT OR REPLACE INTO telemetry (
                        id, timestamp, route, provider, model, latency_ms,
                        tokens_in, tokens_out, cost_usd, success, error,
                        policy, hedge_triggered, fallback_used, circuit_open,
                        metadata, feedback_rating, feedback_notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [self._record_to_row(r) for r in batch])

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _write)
        log.debug(f"Flushed {len(batch)} telemetry records")

    async def flush(self) -> None:
        """Force flush current batch."""
        async with self._batch_lock:
            await self._flush_batch()

    async def _flush_loop(self) -> None:
        """Background flush loop."""
        while self._running:
            try:
                await asyncio.sleep(self.config.flush_interval_seconds)
                async with self._batch_lock:
                    await self._flush_batch()
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error(f"Telemetry flush error: {e}")

    async def query(self, query: TelemetryQuery) -> list[TelemetryRecord]:
        """Query telemetry records."""
        def _query():
            with self._db() as conn:
                sql = "SELECT * FROM telemetry WHERE 1=1"
                params = []

                if query.route:
                    sql += " AND route = ?"
                    params.append(query.route.value)
                if query.provider:
                    sql += " AND provider = ?"
                    params.append(query.provider)
                if query.model:
                    sql += " AND model = ?"
                    params.append(query.model)
                if query.success is not None:
                    sql += " AND success = ?"
                    params.append(1 if query.success else 0)
                if query.start_time:
                    sql += " AND timestamp >= ?"
                    params.append(query.start_time)
                if query.end_time:
                    sql += " AND timestamp <= ?"
                    params.append(query.end_time)

                sql += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
                params.extend([query.limit, query.offset])

                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_record(row) for row in rows]

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _query)

    async def get_stats(
        self,
        route: Route | None = None,
        provider: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> TelemetryStats:
        """Get aggregated telemetry statistics."""
        def _stats():
            with self._db() as conn:
                sql = """
                    SELECT
                        COUNT(*) as total,
                        SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as successful,
                        SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) as failed,
                        AVG(latency_ms) as avg_latency,
                        SUM(tokens_in) as total_tokens_in,
                        SUM(tokens_out) as total_tokens_out,
                        SUM(cost_usd) as total_cost
                    FROM telemetry WHERE 1=1
                """
                params = []
                if route:
                    sql += " AND route = ?"
                    params.append(route.value)
                if provider:
                    sql += " AND provider = ?"
                    params.append(provider)
                if start_time:
                    sql += " AND timestamp >= ?"
                    params.append(start_time)
                if end_time:
                    sql += " AND timestamp <= ?"
                    params.append(end_time)

                row = conn.execute(sql, params).fetchone()

                stats = TelemetryStats(
                    total_requests=row["total"] or 0,
                    successful_requests=row["successful"] or 0,
                    failed_requests=row["failed"] or 0,
                    avg_latency_ms=row["avg_latency"] or 0.0,
                    total_tokens_in=row["total_tokens_in"] or 0,
                    total_tokens_out=row["total_tokens_out"] or 0,
                    total_cost_usd=row["total_cost"] or 0.0,
                )

                # By provider
                if not provider:
                    rows = conn.execute("""
                        SELECT provider, COUNT(*) as cnt,
                               AVG(latency_ms) as avg_lat,
                               SUM(cost_usd) as cost,
                               SUM(tokens_in) as tin,
                               SUM(tokens_out) as tout
                        FROM telemetry WHERE 1=1
                        GROUP BY provider
                    """, [] if not route else [route.value]).fetchall()
                    for r in rows:
                        stats.by_provider[r["provider"]] = {
                            "requests": r["cnt"],
                            "avg_latency_ms": r["avg_lat"],
                            "cost_usd": r["cost"],
                            "tokens_in": r["tin"],
                            "tokens_out": r["tout"],
                        }

                # By route
                if not route:
                    rows = conn.execute("""
                        SELECT route, COUNT(*) as cnt,
                               AVG(latency_ms) as avg_lat,
                               SUM(cost_usd) as cost
                        FROM telemetry GROUP BY route
                    """).fetchall()
                    for r in rows:
                        stats.by_route[r["route"]] = {
                            "requests": r["cnt"],
                            "avg_latency_ms": r["avg_lat"],
                            "cost_usd": r["cost"],
                        }

                # By model
                rows = conn.execute("""
                    SELECT model, COUNT(*) as cnt,
                           AVG(latency_ms) as avg_lat,
                           SUM(cost_usd) as cost,
                           SUM(tokens_in) as tin,
                           SUM(tokens_out) as tout
                    FROM telemetry WHERE 1=1
                    GROUP BY model ORDER BY cnt DESC LIMIT 20
                """).fetchall()
                for r in rows:
                    stats.by_model[r["model"]] = {
                        "requests": r["cnt"],
                        "avg_latency_ms": r["avg_lat"],
                        "cost_usd": r["cost"],
                        "tokens_in": r["tin"],
                        "tokens_out": r["tout"],
                    }

                return stats

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _stats)

    async def submit_feedback(self, event_id: str, rating: int, notes: str | None = None) -> bool:
        """Submit user feedback for a telemetry event."""
        def _feedback():
            with self._db() as conn:
                cur = conn.execute("""
                    UPDATE telemetry
                    SET feedback_rating = ?, feedback_notes = ?
                    WHERE id = ?
                """, (rating, notes, event_id))
                return cur.rowcount > 0

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _feedback)

    async def cleanup_old(self, days: int | None = None) -> int:
        """Remove telemetry records older than retention period."""
        retention_days = days or self.config.retention_days
        cutoff = time.time() - (retention_days * 86400)

        def _cleanup():
            with self._db() as conn:
                cur = conn.execute("DELETE FROM telemetry WHERE timestamp < ?", (cutoff,))
                return cur.rowcount

        loop = asyncio.get_event_loop()
        deleted = await loop.run_in_executor(None, _cleanup)
        if deleted:
            log.info(f"Cleaned up {deleted} old telemetry records")
        return int(deleted)

    async def export(self, query: TelemetryQuery | None = None) -> list[dict]:
        """Export telemetry as list of dicts."""
        if query is None:
            query = TelemetryQuery(limit=10000)
        records = await self.query(query)
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp,
                "datetime": r.dt.isoformat(),
                "route": r.route.value,
                "provider": r.provider,
                "model": r.model,
                "latency_ms": r.latency_ms,
                "tokens_in": r.tokens_in,
                "tokens_out": r.tokens_out,
                "cost_usd": r.cost_usd,
                "success": r.success,
                "error": r.error,
                "policy": r.policy.value,
                "hedge_triggered": r.hedge_triggered,
                "fallback_used": r.fallback_used,
                "circuit_open": r.circuit_open,
                "metadata": r.metadata,
                "feedback_rating": r.feedback_rating,
                "feedback_notes": r.feedback_notes,
            }
            for r in records
        ]


# ── Synchronous facade (for non-async callers) ──────────────────────────────
class SyncTelemetry:
    """Synchronous facade over :class:`TelemetryStore`.

    Mirrors :class:`SyncCircuitBreaker` / :class:`SyncBudget`: the plugin
    adapter's feedback hooks (``api_request_error`` / ``post_api_request``) run
    inside a synchronous middleware callback and must never perform async I/O,
    so this class writes telemetry rows straight to the same SQLite ``telemetry``
    table the async store uses — aggregations therefore reflect BOTH the async
    ``router.route()`` path (latency + hedge wins) and the sync adapter hooks
    (failures, token usage, success attribution) in one place.

    The schema is identical to the one created by ``TelemetryStore._init_db`` so
    the two writers share state safely (SQLite WAL + busy_timeout handle
    concurrent access; telemetry writes are best-effort and never raise into the
    request path).
    """

    def __init__(self, db_path: str = "telemetry.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        from pathlib import Path as _P

        _P(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry (
                    id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    route TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    tokens_in INTEGER NOT NULL,
                    tokens_out INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    success INTEGER NOT NULL,
                    error TEXT,
                    policy TEXT NOT NULL,
                    hedge_triggered INTEGER NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    circuit_open INTEGER NOT NULL,
                    hedge_winner TEXT,
                    metadata TEXT,
                    feedback_rating INTEGER,
                    feedback_notes TEXT,
                    created_at REAL NOT NULL
                )
                """
            )
            # v4.3.0: hedge winner dimension. Idempotent ALTER (no-op on fresh DB).
            try:
                conn.execute(
                    "ALTER TABLE telemetry ADD COLUMN hedge_winner TEXT"
                )
            except sqlite3.OperationalError:
                # column already exists
                pass

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Synchronous recorders (used by the adapter hooks) ──────────────────
    def record_success(
        self,
        *,
        provider: str,
        model: str = "",
        route: str = "chat",
        policy: str = "balanced",
        latency_ms: int = 0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        hedge_triggered: bool = False,
        fallback_used: bool = False,
        circuit_open: bool = False,
        metadata: dict | None = None,
    ) -> None:
        self._insert(
            provider=provider,
            model=model,
            route=route,
            policy=policy,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            success=True,
            error=None,
            hedge_triggered=hedge_triggered,
            fallback_used=fallback_used,
            circuit_open=circuit_open,
            metadata=metadata,
        )

    def record_failure(
        self,
        *,
        provider: str,
        model: str = "",
        route: str = "chat",
        policy: str = "balanced",
        latency_ms: int = 0,
        error: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._insert(
            provider=provider,
            model=model,
            route=route,
            policy=policy,
            latency_ms=latency_ms,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
            success=False,
            error=error,
            hedge_triggered=False,
            fallback_used=False,
            circuit_open=False,
            metadata=metadata,
        )

    def _insert(
        self,
        *,
        provider: str,
        model: str,
        route: str,
        policy: str,
        latency_ms: int,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        success: bool,
        error: str | None,
        hedge_triggered: bool,
        fallback_used: bool,
        circuit_open: bool,
        metadata: dict | None,
        hedge_winner: str | None = None,
    ) -> None:
        try:
            with self._lock:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO telemetry (
                            id, timestamp, route, provider, model, latency_ms,
                            tokens_in, tokens_out, cost_usd, success, error,
                            policy, hedge_triggered, fallback_used, circuit_open,
                            hedge_winner, metadata, feedback_rating, feedback_notes,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            time.time(),
                            route,
                            provider,
                            model,
                            int(latency_ms),
                            int(tokens_in),
                            int(tokens_out),
                            float(cost_usd),
                            1 if success else 0,
                            error,
                            policy,
                            1 if hedge_triggered else 0,
                            1 if fallback_used else 0,
                            1 if circuit_open else 0,
                            hedge_winner,
                            json.dumps(metadata) if metadata else None,
                            None,
                            None,
                            time.time(),
                        ),
                    )
        except Exception as exc:  # telemetry must NEVER break the request path
            log.warning(f"SyncTelemetry write failed: {exc}")

    def record_hedge(
        self,
        winner: str,
        name: str = "hedge",
        delay: float = 0.0,
        elapsed: float = 0.0,
        route: str = "chat",
        policy: str = "balanced",
    ) -> None:
        """Record the outcome of a hedge race (v4.3.0).

        Persists which leg won (``winner`` in ``{"primary", "hedge", "none"}``)
        so ``get_hedge_win_rate()`` can later compute primary-vs-hedge win
        ratios. Signature matches the hook the :class:`HedgeExecutor` already
        calls (``telemetry.record_hedge(winner, name, delay, elapsed)``), so
        passing a :class:`SyncTelemetry` instance as the executor's ``telemetry``
        sink makes the race outcome flow straight into the telemetry store.

        Never raises — telemetry must not break the request path.
        """
        try:
            self._insert(
                provider=name or "hedge",
                model="",
                route=route,
                policy=policy,
                latency_ms=int((elapsed or 0.0) * 1000),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                success=True,
                error=None,
                hedge_triggered=True,
                fallback_used=False,
                circuit_open=False,
                metadata={
                    "hedge": True,
                    "delay": delay,
                    "elapsed": elapsed,
                },
                hedge_winner=winner,
            )
        except Exception as exc:  # pragma: no cover - defensive
            log.debug(f"record_hedge failed: {exc!r}")


def get_hedge_win_rate(db_path: str = "telemetry.db") -> dict:
    """Query the hedge win rate from the shared telemetry table (v4.3.0).

    Computes how often each leg of a hedge race won. Reads directly from the
    SQLite ``telemetry`` table (the same table written by both the async
    :class:`TelemetryStore` and the synchronous :class:`SyncTelemetry` facade
    via ``record_hedge``), so it reflects every recorded race. Purely
    synchronous so it can be called from any context (CLI, eval sweep, test)
    without an event loop.

    Returns a dict with these keys:
      * attempts      — number of recorded hedge races (hedge_winner IS NOT NULL)
      * primary_wins  — races won by the primary leg
      * hedge_wins    — races won by the hedge leg
      * no_winner     — races that finished with winner="none" (both legs failed)
      * hedge_win_rate   — hedge_wins / attempts (0.0 when attempts == 0)
      * primary_win_rate — primary_wins / attempts (0.0 when attempts == 0)
    """
    sync = SyncTelemetry(db_path)
    try:
        with sync._lock:
            with sync._connect() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS attempts,
                        SUM(CASE WHEN hedge_winner = 'primary' THEN 1 ELSE 0 END) AS primary_wins,
                        SUM(CASE WHEN hedge_winner = 'hedge'   THEN 1 ELSE 0 END) AS hedge_wins,
                        SUM(CASE WHEN hedge_winner = 'none'    THEN 1 ELSE 0 END) AS no_winner
                    FROM telemetry
                    WHERE hedge_winner IS NOT NULL
                    """
                ).fetchone()
        attempts = int(row["attempts"] or 0)
        primary_wins = int(row["primary_wins"] or 0)
        hedge_wins = int(row["hedge_wins"] or 0)
        no_winner = int(row["no_winner"] or 0)
        return {
            "attempts": attempts,
            "primary_wins": primary_wins,
            "hedge_wins": hedge_wins,
            "no_winner": no_winner,
            "hedge_win_rate": (hedge_wins / attempts) if attempts > 0 else 0.0,
            "primary_win_rate": (primary_wins / attempts) if attempts > 0 else 0.0,
        }
    except Exception as exc:
        log.warning(f"get_hedge_win_rate failed: {exc}")
        return {
            "attempts": 0,
            "primary_wins": 0,
            "hedge_wins": 0,
            "no_winner": 0,
            "hedge_win_rate": 0.0,
            "primary_win_rate": 0.0,
        }


def get_telemetry_metrics(db_path: str = "telemetry.db") -> dict:
    """Aggregate telemetry into a single consolidated metrics dict.

    Reads directly from the SQLite ``telemetry`` table (the same table written
    by both the async :class:`TelemetryStore` and the synchronous
    :class:`SyncTelemetry` facade) and returns latency, token, failure, and
    hedge-win aggregates. Purely synchronous so it can be called from any
    context (CLI, eval sweep, test) without an event loop.

    Returns a dict with these top-level keys:
      * total_requests, successful_requests, failed_requests
      * avg_latency_ms, p95_latency_ms
      * total_tokens_in, total_tokens_out, total_cost_usd
      * hedge (wins, attempts, win_rate)
      * by_provider (per-provider requests/latency/cost/tokens)
      * by_route (per-route requests/latency/cost)
    """
    sync = SyncTelemetry(db_path)
    try:
        with sync._lock:
            with sync._connect() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS successful,
                        SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS failed,
                        AVG(latency_ms) AS avg_latency,
                        SUM(tokens_in) AS total_tokens_in,
                        SUM(tokens_out) AS total_tokens_out,
                        SUM(cost_usd) AS total_cost,
                        SUM(CASE WHEN hedge_triggered = 1 THEN 1 ELSE 0 END) AS hedge_wins
                    FROM telemetry
                    """
                ).fetchone()

                latencies = [r[0] for r in conn.execute(
                    "SELECT latency_ms FROM telemetry ORDER BY latency_ms"
                ).fetchall()]
                p95_latency = _percentile(latencies, 95) if latencies else 0.0

                by_provider_rows = conn.execute(
                    """
                    SELECT provider, COUNT(*) AS cnt,
                           AVG(latency_ms) AS avg_lat,
                           SUM(cost_usd) AS cost,
                           SUM(tokens_in) AS tin,
                           SUM(tokens_out) AS tout
                    FROM telemetry GROUP BY provider
                    """
                ).fetchall()
                by_route_rows = conn.execute(
                    """
                    SELECT route, COUNT(*) AS cnt,
                           AVG(latency_ms) AS avg_lat,
                           SUM(cost_usd) AS cost
                    FROM telemetry GROUP BY route
                    """
                ).fetchall()

        metrics = {
            "total_requests": row["total"] or 0,
            "successful_requests": row["successful"] or 0,
            "failed_requests": row["failed"] or 0,
            "avg_latency_ms": round(row["avg_latency"] or 0.0, 3),
            "p95_latency_ms": p95_latency,
            "total_tokens_in": row["total_tokens_in"] or 0,
            "total_tokens_out": row["total_tokens_out"] or 0,
            "total_cost_usd": round(row["total_cost"] or 0.0, 6),
            "hedge": {
                "wins": row["hedge_wins"] or 0,
                "attempts": row["total"] or 0,
                "win_rate": (
                    round((row["hedge_wins"] or 0) / (row["total"] or 1), 4)
                    if (row["total"] or 0) > 0
                    else 0.0
                ),
            },
            "by_provider": {
                r["provider"]: {
                    "requests": r["cnt"],
                    "avg_latency_ms": round(r["avg_lat"] or 0.0, 3),
                    "cost_usd": round(r["cost"] or 0.0, 6),
                    "tokens_in": r["tin"] or 0,
                    "tokens_out": r["tout"] or 0,
                }
                for r in by_provider_rows
            },
            "by_route": {
                r["route"]: {
                    "requests": r["cnt"],
                    "avg_latency_ms": round(r["avg_lat"] or 0.0, 3),
                    "cost_usd": round(r["cost"] or 0.0, 6),
                }
                for r in by_route_rows
            },
        }
        return metrics
    except Exception as exc:
        log.warning(f"get_telemetry_metrics failed: {exc}")
        return {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_tokens_in": 0,
            "total_tokens_out": 0,
            "total_cost_usd": 0.0,
            "hedge": {"wins": 0, "attempts": 0, "win_rate": 0.0},
            "by_provider": {},
            "by_route": {},
        }


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (values must be pre-sorted ascending)."""
    if not values:
        return 0.0
    import math

    rank = max(0, min(len(values) - 1, int(math.ceil((pct / 100.0) * len(values))) - 1))
    return float(values[rank])


# Convenience function
async def create_telemetry_store(config: TelemetryConfig) -> TelemetryStore:
    """Create and start telemetry store."""
    store = TelemetryStore(config)
    await store.start()
    return store
