"""
hermes_routing/telemetry.py — SQLite-backed telemetry with async batching.
WAL mode for concurrent access, retention policies, feedback support.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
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
                    metadata TEXT,
                    feedback_rating INTEGER,
                    feedback_notes TEXT,
                    created_at REAL NOT NULL
                )
            """)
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


# Convenience function
async def create_telemetry_store(config: TelemetryConfig) -> TelemetryStore:
    """Create and start telemetry store."""
    store = TelemetryStore(config)
    await store.start()
    return store
