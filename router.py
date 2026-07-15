"""
hermes_routing/router.py — Core routing engine with policy-based selection,
hedging, fallback, circuit breaker integration, and budget enforcement.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .circuit_breaker import CircuitBreaker
from .config import RouterConfig
from .contract import (
    Policy,
    ProviderTier,
    Route,
)
from .models import (
    BudgetConfig,
    ChatCompletionRequest,
    CircuitState,
    Decision,
    Message,
    ProviderHealth,
    ProviderRuntime,
    RoutePolicyInternal,
    RouteRequestInternal,
    RouteResponseInternal,
    TelemetryRecord,
)
from .models import (
    ProviderSpec as InternalProviderSpec,
)
from .provider_gateway import (
    ProviderAPIError,
    ProviderCallResult,
    ProviderGateway,
    ProviderGatewayError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from .telemetry import TelemetryStore

log = logging.getLogger("hermes.routing.router")


@dataclass
class ProviderChoice:
    """Selected provider with scoring details."""
    provider: InternalProviderSpec
    model: str
    estimated_latency_ms: int
    estimated_cost_per_1k: float
    quality_score: float
    reason: str
    score: float


@dataclass
class RoutingContext:
    """Context for a routing decision."""
    request: RouteRequestInternal
    policy: RoutePolicyInternal
    available_providers: list[InternalProviderSpec]
    budget: BudgetTracker
    circuit_breaker: CircuitBreaker
    telemetry: TelemetryStore


class BudgetTracker:
    """Tracks spending against budgets with async persistence."""

    def __init__(self, db_path: str | None = None):
        self._spending: dict[str, dict[str, float]] = {}
        self._lock = asyncio.Lock()
        self._db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        if not self._db_path:
            return
        import sqlite3
        from pathlib import Path
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS budget_spending (
                    route TEXT PRIMARY KEY,
                    daily_spent REAL DEFAULT 0,
                    monthly_spent REAL DEFAULT 0,
                    last_daily_reset REAL DEFAULT 0,
                    last_monthly_reset REAL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
            """)

    async def close(self) -> None:
        """Release resources / flush pending state.

        BudgetTracker opens a short-lived SQLite connection per operation, so
        there is no long-lived handle to close; this method exists for symmetry
        with the other components and to make shutdown ordering explicit.
        """

    async def _load(self, route: str) -> dict[str, float]:
        if not self._db_path:
            return self._spending.get(route, {"daily": 0.0, "monthly": 0.0})
        import sqlite3
        def _load():
            with sqlite3.connect(self._db_path) as conn:
                row = conn.execute(
                    "SELECT daily_spent, monthly_spent FROM budget_spending WHERE route = ?", (route,)
                ).fetchone()
                if row:
                    return {"daily": row[0], "monthly": row[1]}
                return {"daily": 0.0, "monthly": 0.0}
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(None, _load)

    async def _save(self, route: str, daily: float, monthly: float) -> None:
        if not self._db_path:
            self._spending[route] = {"daily": daily, "monthly": monthly}
            return
        import sqlite3
        def _save():
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("""
                    INSERT INTO budget_spending (route, daily_spent, monthly_spent, last_daily_reset, last_monthly_reset, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(route) DO UPDATE SET
                        daily_spent=excluded.daily_spent,
                        monthly_spent=excluded.monthly_spent,
                        updated_at=excluded.updated_at
                """, (route, daily, monthly, time.time(), time.time(), time.time()))
        import asyncio
        await asyncio.get_event_loop().run_in_executor(None, _save)

    async def check_budget(self, route: str, budget_config: BudgetConfig, estimated_cost: float) -> tuple[bool, str | None]:
        """Check if estimated cost fits within budget."""
        spending = await self._load(route)
        daily_spent = spending["daily"]
        monthly_spent = spending["monthly"]

        if daily_spent + estimated_cost > budget_config.daily_limit_usd:
            return False, f"Daily budget exceeded: ${daily_spent:.2f} + ${estimated_cost:.4f} > ${budget_config.daily_limit_usd:.2f}"

        if monthly_spent + estimated_cost > budget_config.monthly_limit_usd:
            return False, f"Monthly budget exceeded: ${monthly_spent:.2f} + ${estimated_cost:.4f} > ${budget_config.monthly_limit_usd:.2f}"

        daily_pct = (daily_spent + estimated_cost) / budget_config.daily_limit_usd if budget_config.daily_limit_usd > 0 else 0
        if daily_pct >= budget_config.alert_threshold_pct:
            log.warning(f"Daily budget alert for {route}: {daily_pct:.1%} used")

        return True, None

    async def record_spending(self, route: str, cost: float) -> None:
        """Record actual spending."""
        spending = await self._load(route)
        daily = spending["daily"] + cost
        monthly = spending["monthly"] + cost
        await self._save(route, daily, monthly)

    async def get_spending(self, route: str) -> dict[str, float]:
        """Get current spending for a route."""
        return await self._load(route)

    async def reset_daily(self) -> None:
        """Reset daily spending (called by cron)."""
        if not self._db_path:
            return
        import sqlite3
        def _reset():
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("UPDATE budget_spending SET daily_spent = 0, last_daily_reset = ?", (time.time(),))
        import asyncio
        await asyncio.get_event_loop().run_in_executor(None, _reset)

    async def reset_monthly(self) -> None:
        """Reset monthly spending (called by cron)."""
        if not self._db_path:
            return
        import sqlite3
        def _reset():
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("UPDATE budget_spending SET monthly_spent = 0, last_monthly_reset = ?", (time.time(),))
        import asyncio
        await asyncio.get_event_loop().run_in_executor(None, _reset)


class SyncBudget:
    """Synchronous wrapper for :class:`BudgetTracker` in non-async contexts.

    Mirrors :class:`SyncCircuitBreaker`: when no event loop is running we
    drive the coroutine directly; when a loop is already running (e.g. we are
    inside the agent's request path) we run the coroutine in a dedicated
    worker thread with its own loop. The budget state is SQLite-backed, so
    crossing a thread boundary is safe.
    """

    def __init__(self, budget: BudgetTracker):
        self._budget = budget
        self._loop = None

    def _run(self, coro: Any) -> Any:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            new_loop = asyncio.new_event_loop()
            try:
                return new_loop.run_until_complete(coro)
            finally:
                new_loop.close()

        import concurrent.futures

        result: list[Any] = []
        exc: list[BaseException] = []

        def _worker() -> None:
            t_loop = asyncio.new_event_loop()
            try:
                result.append(t_loop.run_until_complete(coro))
            except BaseException as e:  # noqa: BLE001 - propagate to caller
                exc.append(e)
            finally:
                t_loop.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_worker)
            fut.result()
        if exc:
            raise exc[0]
        return result[0]

    def record_spending(self, route: str, cost: float) -> None:
        self._run(self._budget.record_spending(route, cost))

    def get_spending(self, route: str) -> dict[str, float]:
        return self._run(self._budget.get_spending(route))

    def check_budget(self, route: str, budget_config: BudgetConfig, estimated_cost: float) -> tuple[bool, str | None]:
        return self._run(self._budget.check_budget(route, budget_config, estimated_cost))


class Router:
    """
    Core routing engine implementing:
    - Policy-based provider selection (cost, latency, quality, balanced)
    - Hedging with configurable thresholds
    - Fallback with circuit breaker awareness
    - Budget enforcement
    - Telemetry recording
    """

    def __init__(
        self,
        config: RouterConfig,
        gateway: ProviderGateway,
        circuit_breaker: CircuitBreaker,
        budget: BudgetTracker,
        telemetry: TelemetryStore | None = None,
    ):
        self.config = config
        self.gateway = gateway
        self.circuit_breaker = circuit_breaker
        self.telemetry = telemetry
        self.budget = budget
        # Synchronous wrapper for the circuit breaker, used by the decision
        # oracle (``decide()`` / ``_select_provider_sync``) which runs inside a
        # synchronous middleware callback and must not perform network I/O.
        from .circuit_breaker import SyncCircuitBreaker
        self._sync_cb = SyncCircuitBreaker(circuit_breaker)
        # Synchronous budget facade, used by the post_api_request hook to
        # reconcile live token spending without blocking the request path.
        self._sync_budget = SyncBudget(budget)
        self._provider_runtimes: dict[str, ProviderRuntime] = {}
        self._init_provider_runtimes()

        # Retry configuration (can be overridden via config)
        self._max_retries = 3
        self._base_retry_delay = 1.0  # seconds
        self._max_retry_delay = 30.0  # seconds
        self._retry_jitter = 0.1  # 10% jitter

    def _init_provider_runtimes(self) -> None:
        """Initialize provider runtimes from config."""
        for name, spec in self.config.providers.items():
            health = ProviderHealth(provider=name)
            self._provider_runtimes[name] = ProviderRuntime(spec=spec, health=health)

    def _build_chat_request(self, request: RouteRequestInternal) -> ChatCompletionRequest:
        """Convert internal request to chat completion request."""
        messages = [
            Message(role=m.get("role", "user"), content=m.get("content", ""))
            for m in request.messages
        ]
        return ChatCompletionRequest(
            model=request.model or "",
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=request.stream,
            tools=request.tools,
            tool_choice="auto" if request.tools else None,
        )

    def _estimate_cost(self, provider: InternalProviderSpec, model: str, tokens_in: int, tokens_out: int) -> float:
        """Estimate cost for a provider/model/token combination."""
        cost_in = (tokens_in / 1000) * provider.pricing_per_1k_in
        cost_out = (tokens_out / 1000) * provider.pricing_per_1k_out
        return cost_in + cost_out

    def _estimate_tokens(self, request: RouteRequestInternal) -> tuple[int, int]:
        """Rough token estimation from messages."""
        total_chars = sum(len(m.get("content", "")) for m in request.messages)
        tokens_in = max(total_chars // 4, 1)
        tokens_out = request.max_tokens or 1000
        return tokens_in, tokens_out

    def _calculate_retry_delay(self, attempt: int) -> float:
        """Calculate delay with exponential backoff and jitter."""
        base: float = self._base_retry_delay
        cap: float = self._max_retry_delay
        jitter_factor: float = self._retry_jitter
        delay = min(base * (2 ** attempt), cap)
        jitter = delay * jitter_factor * random.uniform(-1, 1)
        return float(max(0, delay + jitter))

    async def _execute_with_retry(
        self,
        provider: InternalProviderSpec,
        model: str,
        chat_request: ChatCompletionRequest,
        request_id: str,
        stream: bool,
    ) -> ProviderCallResult:
        """Execute a request with exponential backoff retry on retryable errors."""
        last_error = None

        for attempt in range(self._max_retries + 1):
            try:
                result = await self.gateway.chat_completion(
                    provider,
                    model,
                    chat_request,
                    stream=stream,
                )

                # Success - return result
                if not result.error:
                    return result

                # Check if error is retryable
                if not result.error.retryable:
                    return result  # Non-retryable error, return immediately

                last_error = result.error
                log.warning(
                    f"[{request_id}] Attempt {attempt + 1}/{self._max_retries + 1} failed for {provider.name}: {result.error}. "
                    f"Retryable: {result.error.retryable}"
                )

            except ProviderAPIError as e:
                last_error = e
                if not e.retryable:
                    raise  # Non-retryable, bubble up immediately
                log.warning(
                    f"[{request_id}] Attempt {attempt + 1}/{self._max_retries + 1} failed for {provider.name}: {e}. Retryable: {e.retryable}"
                )

            except ProviderTimeoutError as e:
                last_error = e
                log.warning(
                    f"[{request_id}] Attempt {attempt + 1}/{self._max_retries + 1} timeout for {provider.name}: {e}"
                )

            except ProviderUnavailableError as e:
                last_error = e
                log.warning(
                    f"[{request_id}] Attempt {attempt + 1}/{self._max_retries + 1} unavailable for {provider.name}: {e}"
                )

            except Exception as e:
                last_error = ProviderGatewayError(str(e), provider.name, "UNKNOWN", retryable=True)
                log.warning(
                    f"[{request_id}] Attempt {attempt + 1}/{self._max_retries + 1} unexpected error for {provider.name}: {e}"
                )

            # If we've exhausted retries, break
            if attempt >= self._max_retries:
                break

            # Wait before retry with exponential backoff
            delay = self._calculate_retry_delay(attempt)
            log.info(f"[{request_id}] Retrying {provider.name} in {delay:.2f}s (attempt {attempt + 2}/{self._max_retries + 1})")
            await asyncio.sleep(delay)

        # All retries exhausted
        return ProviderCallResult(
            provider=provider.name,
            model=model,
            error=ProviderGatewayError(
                f"Max retries ({self._max_retries}) exceeded. Last error: {last_error}",
                provider.name,
                "MAX_RETRIES_EXCEEDED",
                retryable=False,
            ),
            latency_ms=0,
            request_id=request_id,
        )

    def _score_provider(
        self,
        provider: InternalProviderSpec,
        model: str,
        policy: RoutePolicyInternal,
        health: ProviderHealth,
        estimated_latency: int,
        estimated_cost: float,
    ) -> float:
        """Score provider based on policy. Higher is better."""
        base_quality = 0.7 if provider.tier == ProviderTier.PAID else (0.5 if provider.tier == ProviderTier.FREE else 0.8)

        health_factor = 1.0 - health.failure_rate
        if health.state.name == "OPEN":
            health_factor = 0.0
        elif health.state.name == "HALF_OPEN":
            health_factor *= 0.5

        if policy.policy == Policy.CHEAPEST:
            cost_score = 1.0 / (1.0 + estimated_cost * 100)
            return cost_score * 0.7 + health_factor * 0.3

        elif policy.policy == Policy.FASTEST:
            latency_score = 1.0 / (1.0 + estimated_latency / 1000)
            return latency_score * 0.7 + health_factor * 0.3

        elif policy.policy == Policy.BEST_QUALITY:
            return base_quality * 0.7 + health_factor * 0.3

        elif policy.policy == Policy.THROUGHPUT:
            throughput_score = min(provider.rpm_limit / 100, 1.0) * (1.0 / (1.0 + estimated_latency / 2000))
            return throughput_score * 0.6 + health_factor * 0.4

        elif policy.policy == Policy.COST_PER_TOKEN:
            cost_score = 1.0 / (1.0 + estimated_cost * 50)
            return cost_score * 0.6 + health_factor * 0.4

        elif policy.policy == Policy.LOCAL_FIRST:
            local_bonus = 2.0 if provider.tier == ProviderTier.LOCAL else 0.0
            return (base_quality + local_bonus) * 0.6 + health_factor * 0.4

        else:  # BALANCED
            quality_score = base_quality * 0.4
            cost_score = (1.0 / (1.0 + estimated_cost * 50)) * 0.3
            latency_score = (1.0 / (1.0 + estimated_latency / 2000)) * 0.2
            health_score = health_factor * 0.1
            return quality_score + cost_score + latency_score + health_score

    def _filter_providers(
        self,
        providers: list[InternalProviderSpec],
        policy: RoutePolicyInternal,
        request: RouteRequestInternal,
    ) -> list[InternalProviderSpec]:
        """Filter providers by policy constraints."""
        filtered = []

        for p in providers:
            if p.tier not in policy.preferred_tiers:
                continue

            # A provider whose model list contains the wildcard "*" is a
            # pass-through (e.g. the live Hermes runtime registered by the
            # adapter) and accepts any requested model.
            is_passthrough = "*" in p.models
            if request.model and not is_passthrough and request.model not in p.models:
                continue

            if request.tools and not p.supports_tools:
                continue
            if any("image" in str(m.get("content", "")).lower() for m in request.messages) and not p.supports_vision:
                continue

            est_tokens_in, est_tokens_out = self._estimate_tokens(request)
            if est_tokens_in + est_tokens_out > p.max_context:
                continue

            filtered.append(p)

        return filtered

    async def _select_provider(
        self,
        request: RouteRequestInternal,
        policy: RoutePolicyInternal,
    ) -> ProviderChoice:
        """Select best provider based on policy."""
        available = list(self.config.providers.values())
        filtered = self._filter_providers(available, policy, request)

        if not filtered:
            raise ValueError(f"No providers match policy {policy.policy} for route {policy.route}")

        est_tokens_in, est_tokens_out = self._estimate_tokens(request)

        choices = []
        for provider in filtered:
            health = await self.circuit_breaker.async_get_health(provider.name)

            can_execute, reason = await self.circuit_breaker.async_can_execute(provider.name)
            if not can_execute:
                log.debug(f"Circuit breaker blocks {provider.name}: {reason}")
                continue

            est_latency = int(health.latency_ms) if health.latency_ms > 0 else 1000
            est_cost = self._estimate_cost(provider, request.model or provider.models[0], est_tokens_in, est_tokens_out)

            budget_ok, budget_reason = await self.budget.check_budget(
                request.route.value if hasattr(request.route, 'value') else str(request.route),
                self.config.get_budget(request.route.value if hasattr(request.route, 'value') else str(request.route)),
                est_cost,
            )
            if not budget_ok:
                log.debug(f"Budget blocks {provider.name}: {budget_reason}")
                continue

            score = self._score_provider(provider, request.model or provider.models[0], policy, health, est_latency, est_cost)

            model = request.model or provider.models[0]
            quality = 0.7 if provider.tier == ProviderTier.PAID else (0.5 if provider.tier == ProviderTier.FREE else 0.8)

            choices.append(ProviderChoice(
                provider=provider,
                model=model,
                estimated_latency_ms=est_latency,
                estimated_cost_per_1k=est_cost,
                quality_score=quality,
                reason=f"Policy {policy.policy.value}, score {score:.3f}",
                score=score,
            ))

        if not choices:
            raise ValueError("No available providers after filtering (circuit breakers, budget, capabilities)")

        choices.sort(key=lambda c: c.score, reverse=True)
        return choices[0]

    async def _execute_with_fallback(
        self,
        request: RouteRequestInternal,
        policy: RoutePolicyInternal,
        primary_choice: ProviderChoice,
    ) -> RouteResponseInternal:
        """Execute request with fallback chain."""
        request_id = request.request_id
        fallback_used = False
        circuit_open = False
        last_error = None

        all_providers = list(self.config.providers.values())
        filtered = self._filter_providers(all_providers, policy, request)

        primary_provider = primary_choice.provider
        fallback_providers = [p for p in filtered if p.name != primary_provider.name]

        fallback_choices = []
        est_tokens_in, est_tokens_out = self._estimate_tokens(request)

        for p in fallback_providers:
            health = await self.circuit_breaker.async_get_health(p.name)
            can_execute, _ = await self.circuit_breaker.async_can_execute(p.name)
            if not can_execute:
                continue
            est_latency = int(health.latency_ms) if health.latency_ms > 0 else 1000
            est_cost = self._estimate_cost(p, request.model or p.models[0], est_tokens_in, est_tokens_out)
            score = self._score_provider(p, request.model or p.models[0], policy, health, est_latency, est_cost)
            fallback_choices.append((p, score))

        fallback_choices.sort(key=lambda x: x[1], reverse=True)
        fallback_chain = [primary_choice] + [
            ProviderChoice(
                provider=p, model=request.model or p.models[0],
                estimated_latency_ms=0, estimated_cost_per_1k=0, quality_score=0, reason="fallback", score=s
            )
            for p, s in fallback_choices
        ]

        chat_request = self._build_chat_request(request)

        for i, choice in enumerate(fallback_chain):
            if i > 0:
                fallback_used = True
                log.info(f"[{request_id}] Fallback to {choice.provider.name}/{choice.model}")

            can_execute, reason = await self.circuit_breaker.async_can_execute(choice.provider.name)
            if not can_execute:
                if "OPEN" in reason:
                    circuit_open = True
                continue

            # Use retry logic for each provider attempt
            result = await self._execute_with_retry(
                choice.provider,
                choice.model,
                chat_request,
                request_id,
                stream=request.stream,
            )

            if result.error:
                last_error = result.error
                await self.circuit_breaker.async_record_failure(choice.provider.name, str(result.error))
                # If max retries exceeded (non-retryable), continue to next fallback
                if "MAX_RETRIES_EXCEEDED" in str(result.error.error_code):
                    continue
                # Otherwise it was a non-retryable error from provider, continue to fallback
                continue

            await self.circuit_breaker.async_record_success(choice.provider.name)

            if request.stream:
                return RouteResponseInternal(
                    request_id=request_id,
                    provider=choice.provider,
                    model=choice.model,
                    content="",
                    usage={},
                    latency_ms=0,
                    cost_usd=0,
                    finish_reason="streaming",
                    raw_response={},
                    hedge_triggered=False,
                    fallback_used=fallback_used,
                    circuit_open=circuit_open,
                    success=True,
                )

            content = ""
            if result.response and result.response.choices:
                msg = result.response.choices[0].message
                content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")

            usage = {
                "prompt_tokens": result.tokens.prompt_tokens if result.tokens else 0,
                "completion_tokens": result.tokens.completion_tokens if result.tokens else 0,
                "total_tokens": result.tokens.total_tokens if result.tokens else 0,
            }

            cost = self._estimate_cost(
                choice.provider, choice.model,
                usage["prompt_tokens"], usage["completion_tokens"]
            )

            await self.budget.record_spending(
                request.route.value if hasattr(request.route, 'value') else str(request.route),
                cost
            )

            return RouteResponseInternal(
                request_id=request_id,
                provider=choice.provider,
                model=choice.model,
                content=content,
                usage=usage,
                latency_ms=int(result.latency_ms),
                cost_usd=cost,
                finish_reason=(result.response.choices[0].finish_reason if result.response and result.response.choices else None) or "stop",
                raw_response=result.response.model_dump() if result.response else {},
                hedge_triggered=False,
                fallback_used=fallback_used,
                circuit_open=circuit_open,
                success=True,
            )

        raise Exception(f"All providers failed for route {policy.route.value}: {last_error}")

    async def route(self, request: RouteRequestInternal) -> RouteResponseInternal:
        """Execute a routed request with full policy, hedging, fallback."""
        # Telemetry is attached by HermesRoutingPlugin.initialize() before any
        # async route() call; the sync decision oracle (decide()) is the only
        # path that tolerates a None telemetry.
        assert self.telemetry is not None, "telemetry must be set before async route()"
        start_time = time.time()
        request_id = request.request_id

        route_name = request.route.value if hasattr(request.route, 'value') else str(request.route)
        policy = request.route_policy or self.config.get_route_policy(route_name)

        primary_choice = await self._select_provider(request, policy)

        hedge_triggered = False
        hedge_task = None

        # Check if hedging is enabled for this route and globally
        hedging_enabled = policy.hedge and self.config.hedging.enabled

        async def _execute_primary() -> RouteResponseInternal:
            """Execute primary request with fallback chain."""
            try:
                return await self._execute_with_fallback(request, policy, primary_choice)
            finally:
                # V2.1: signal completion so the hedge logic can avoid firing a
                # redundant parallel call once the primary has already returned
                # (replaces the previous timing-guess TODO).
                primary_done.set()

        # Completion signal for the primary task (V2.1). Lets the hedge check
        # whether the primary already finished instead of relying purely on the
        # hedge-threshold sleep to decide if a hedge is still worthwhile.
        primary_done = asyncio.Event()

        async def _execute_hedge() -> RouteResponseInternal | None:
            """Execute hedge request to fallback provider after threshold."""
            nonlocal hedge_triggered

            # Wait for hedge threshold
            await asyncio.sleep(policy.hedge_threshold_ms / 1000.0)

            # V2.1 (replaces the timing-guess TODO): check the actual primary
            # completion signal instead of guessing. If the primary already
            # finished successfully, a hedge is unnecessary — skip it to avoid a
            # redundant, billable parallel call.
            if primary_done.is_set():
                log.info(f"[{request_id}] Hedge skipped: primary already completed.")
                return None

            # Get fallback providers
            all_providers = list(self.config.providers.values())
            filtered = self._filter_providers(all_providers, policy, request)
            fallback_providers = [p for p in filtered if p.name != primary_choice.provider.name]

            if not fallback_providers:
                # No fallback available for hedging
                return None

            # Score and pick best fallback
            est_tokens_in, est_tokens_out = self._estimate_tokens(request)
            best_fallback = None
            best_score: float = -1

            for p in fallback_providers:
                can_execute, _ = await self.circuit_breaker.async_can_execute(p.name)
                if not can_execute:
                    continue
                health = await self.circuit_breaker.async_get_health(p.name)
                est_latency = int(health.latency_ms) if health.latency_ms > 0 else 1000
                est_cost = self._estimate_cost(p, request.model or p.models[0], est_tokens_in, est_tokens_out)
                score = self._score_provider(p, request.model or p.models[0], policy, health, est_latency, est_cost)
                if score > best_score:
                    best_score = score
                    best_fallback = p

            if not best_fallback:
                return None

            hedge_triggered = True
            log.info(f"[{request_id}] Hedge triggered to {best_fallback.name}/{request.model or best_fallback.models[0]}")

            # Execute hedge with limited attempts
            hedge_choice = ProviderChoice(
                provider=best_fallback,
                model=request.model or best_fallback.models[0],
                estimated_latency_ms=0,
                estimated_cost_per_1k=0,
                quality_score=0,
                reason="hedge",
                score=best_score,
            )

            # Execute hedge with max hedge attempts
            max_attempts = min(self.config.hedging.max_hedge_attempts, 2)
            for attempt in range(max_attempts):
                can_execute, _ = await self.circuit_breaker.async_can_execute(hedge_choice.provider.name)
                if not can_execute:
                    break

                chat_request = self._build_chat_request(request)
                result = await self._execute_with_retry(
                    hedge_choice.provider,
                    hedge_choice.model,
                    chat_request,
                    f"{request_id}_hedge_{attempt}",
                    stream=request.stream,
                )

                if result.error:
                    await self.circuit_breaker.async_record_failure(hedge_choice.provider.name, str(result.error))
                    if "MAX_RETRIES_EXCEEDED" in str(result.error.error_code):
                        continue
                    continue

                await self.circuit_breaker.async_record_success(hedge_choice.provider.name)

                if request.stream:
                    return RouteResponseInternal(
                        request_id=request_id,
                        provider=hedge_choice.provider,
                        model=hedge_choice.model,
                        content="",
                        usage={},
                        latency_ms=0,
                        cost_usd=0,
                        finish_reason="streaming",
                        raw_response={},
                        hedge_triggered=True,
                        fallback_used=False,
                        circuit_open=False,
                        success=True,
                    )

                content = ""
                if result.response and result.response.choices:
                    msg = result.response.choices[0].message
                    content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")

                usage = {
                    "prompt_tokens": result.tokens.prompt_tokens if result.tokens else 0,
                    "completion_tokens": result.tokens.completion_tokens if result.tokens else 0,
                    "total_tokens": result.tokens.total_tokens if result.tokens else 0,
                }

                cost = self._estimate_cost(
                    hedge_choice.provider, hedge_choice.model,
                    usage["prompt_tokens"], usage["completion_tokens"]
                )

                await self.budget.record_spending(route_name, cost)

                return RouteResponseInternal(
                    request_id=request_id,
                    provider=hedge_choice.provider,
                    model=hedge_choice.model,
                    content=content,
                    usage=usage,
                    latency_ms=int(result.latency_ms),
                    cost_usd=cost,
                    finish_reason=(result.response.choices[0].finish_reason if result.response and result.response.choices else None) or "stop",
                    raw_response=result.response.model_dump() if result.response else {},
                    hedge_triggered=True,
                    fallback_used=False,
                    circuit_open=False,
                    success=True,
                )

            return None

        # Execute primary, optionally with hedging
        if hedging_enabled:
            primary_task = asyncio.create_task(_execute_primary())
            hedge_task = asyncio.create_task(_execute_hedge())

            # Wait for first to complete
            done, pending = await asyncio.wait(
                [primary_task, hedge_task],
                return_when=asyncio.FIRST_COMPLETED
            )

            # Cancel pending task
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # Get result from completed task
            for task in done:
                try:
                    result = await task
                    if result is not None:
                        response = result
                        break
                except Exception as e:
                    log.warning(f"[{request_id}] Task failed: {e}")
                    continue
            else:
                # Both failed, try primary result if available
                try:
                    response = await primary_task
                except Exception:
                    raise Exception(f"Both primary and hedge failed for route {policy.route.value}")
        else:
            # No hedging - just execute primary
            response = await _execute_primary()
            hedge_triggered = False

        latency_ms = int((time.time() - start_time) * 1000)
        record = TelemetryRecord(
            id=str(uuid.uuid4()),
            timestamp=start_time,
            route=request.route,
            provider=response.provider.name,
            model=response.model,
            latency_ms=latency_ms,
            tokens_in=response.usage.get("prompt_tokens", 0),
            tokens_out=response.usage.get("completion_tokens", 0),
            cost_usd=response.cost_usd,
            success=response.success,
            error=response.error,
            policy=policy.policy,
            hedge_triggered=hedge_triggered,
            fallback_used=response.fallback_used,
            circuit_open=response.circuit_open,
            metadata=request.metadata,
        )
        await self.telemetry.record(record)

        return response

    def decide(
        self,
        route: Route,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        route_policy: "RoutePolicyInternal | None" = None,
    ) -> Decision:
        """Synchronous decision oracle

        Unlike ``route()`` (which performs the HTTP call itself via
        ProviderGateway), ``decide()`` only consults policy scoring, the
        circuit breaker, and budget to return the provider/model/base_url the
        caller should use. This is the seam used by the Hermes plugin adapter,
        which lets Hermes perform the actual request.

        Returns a ``Decision`` dataclass. On failure raises ``ValueError``
        (no eligible provider) — callers should fall back to the original
        request unchanged.
        """
        from .contract import Route as _Route
        from .models import RouteRequestInternal as _Req

        route_enum = route if isinstance(route, _Route) else _Route(str(route))
        default_model = model
        if not default_model and self.config.providers:
            default_model = next(iter(self.config.providers.values())).models[0]
        request = _Req(
            route=route_enum,
            model=default_model,
            messages=messages or [],
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            stream=stream,
            metadata={},
            route_policy=route_policy,
        )
        # Reuse the async selection logic synchronously via the bundled
        # SyncCircuitBreaker (no network I/O — CB state is in-memory + SQLite).
        choice = self._select_provider_sync(request)
        provider = choice.provider
        return Decision(
            provider=provider.name,
            model=choice.model,
            base_url=provider.base_url,
            api_key_env=provider.api_key_env,
            reason=choice.reason,
            score=choice.score,
        )

    def _select_provider_sync(self, request: RouteRequestInternal) -> ProviderChoice:
        """Synchronous variant of ``_select_provider`` (no network calls).

        v3.0 (safe enforcement): the circuit breaker is the *authority* over
        which providers may be selected. Providers whose breaker is OPEN are
        skipped before scoring, so ``decide()`` never returns a dead endpoint.
        When the breaker-gated, model-filtered pool is exhausted (e.g. every
        cloud provider is OPEN), the oracle relaxes the model constraint and
        falls back to a *local* route pool — keeping the request alive on the
        local endpoint instead of raising and forcing a hard pass-through. This
        is strictly within the plugin's authority: it only changes the
        *model* the request is rewritten to, never the destination endpoint
        (``base_url`` / ``api_key``). Endpoint selection stays owned by Hermes
        Core, exactly as the adapter seam requires.
        """
        route_name = request.route.value if hasattr(request.route, "value") else str(request.route)
        policy = request.route_policy or self.config.get_route_policy(route_name)
        available = list(self.config.providers.values())
        filtered = self._filter_providers(available, policy, request)
        if not filtered:
            raise ValueError(f"No providers match policy {policy.policy} for route {route_name}")

        cb = self._sync_cb
        est_tokens_in, est_tokens_out = self._estimate_tokens(request)

        def _score_pool(pool: list, model_for_scoring: str | None) -> list[ProviderChoice]:
            """Score a list of providers honoring the circuit breaker.

            Returns only providers whose breaker is CLOSED/HALF_OPEN and sorted
            by descending score (the breaker gate is the enforcement point).
            """
            choices: list[ProviderChoice] = []
            for provider in pool:
                health = cb.get_health(provider.name)
                can_execute, reason = cb.can_execute(provider.name)
                if not can_execute:
                    log.debug(f"Circuit breaker blocks {provider.name}: {reason}")
                    continue
                est_latency = int(health.latency_ms) if health.latency_ms > 0 else 1000
                est_cost = self._estimate_cost(
                    provider, model_for_scoring or provider.models[0], est_tokens_in, est_tokens_out
                )
                score = self._score_provider(
                    provider, model_for_scoring or provider.models[0], policy, health, est_latency, est_cost
                )
                quality = 0.7 if provider.tier == ProviderTier.PAID else (
                    0.5 if provider.tier == ProviderTier.FREE else 0.8
                )
                concrete = [m for m in provider.models if m != "*"]
                chosen_model = model_for_scoring or (concrete[0] if concrete else provider.models[0])
                choices.append(ProviderChoice(
                    provider=provider,
                    model=chosen_model,
                    estimated_latency_ms=est_latency,
                    estimated_cost_per_1k=est_cost,
                    quality_score=quality,
                    reason=f"Policy {policy.policy.value}, score {score:.3f}",
                    score=score,
                ))
            choices.sort(key=lambda c: c.score, reverse=True)
            return choices

        # ── Primary pass: model-filtered pool, breaker-gated. ───────────────
        choices = _score_pool(filtered, request.model)
        if choices:
            return choices[0]

        # ── v3.0 safe recovery: every healthy (CLOSED/HALF_OPEN) provider was
        # filtered out by the model constraint — i.e. those that support the
        # requested model all have an OPEN circuit. Relax the model constraint
        # and prefer a LOCAL provider (which the live runtime can serve without
        # any network/endpoint change). This is the "all cloud OPEN -> local"
        # enforcement path. It still honors the breaker: an OPEN local provider
        # is skipped too, so we only ever return a provider that can execute.
        log.info(
            "[v3.0-breaker] requested-model pool exhausted by OPEN breakers; "
            f"relaxing model constraint, preferring LOCAL tier for route '{route_name}'."
        )
        local_pool = [p for p in available if p.tier == ProviderTier.LOCAL]
        local_choices = _score_pool(local_pool, None)
        if local_choices:
            # Mark the decision so the adapter can signal local fallback.
            local_choices[0] = ProviderChoice(
                **{**vars(local_choices[0]), "reason": local_choices[0].reason + " [v3.0 local-fallback]"}
            )
            return local_choices[0]

        # ── Last resort: any provider whose breaker is CLOSED/HALF_OPEN, model
        # unconstrained. Still never returns an OPEN provider.
        any_choices = _score_pool(available, None)
        if any_choices:
            return any_choices[0]

        raise ValueError(
            "No available providers after filtering (all providers OPEN in circuit breaker)"
        )

    async def route_stream(
        self, request: RouteRequestInternal
    ) -> AsyncIterator[str]:
        """Stream a routed request."""
        response = await self.route(request)
        if response.content:
            yield response.content

    async def classify(self, messages: list[dict[str, Any]]) -> Route:
        """Classify messages to a route (simple heuristic)."""
        if not self.config.classification.enabled:
            return Route.CHAT

        content = " ".join(m.get("content", "") for m in messages).lower()

        if any(kw in content for kw in ["code", "function", "class", "debug", "implement", "python", "javascript", "api"]):
            return Route.CODE
        elif any(kw in content for kw in ["reason", "think", "step by step", "analyze", "solve", "logic"]):
            return Route.REASONING
        elif any(kw in content for kw in ["image", "picture", "photo", "visual", "see", "look at"]):
            return Route.VISION
        elif any(kw in content for kw in ["tool", "function", "call", "search", "api", "lookup"]):
            return Route.TOOL_USE

        return Route.CHAT

    async def estimate_cost(self, route: Route, model: str, tokens_in: int, tokens_out: int) -> float:
        """Estimate cost for route/model/token combination."""
        for provider in self.config.providers.values():
            if model in provider.models:
                return self._estimate_cost(provider, model, tokens_in, tokens_out)
        return (tokens_in / 1000) * 0.01 + (tokens_out / 1000) * 0.03

    async def get_provider_health(self) -> dict[str, dict]:
        """Get health status for all providers."""
        health = {}
        for name, runtime in self._provider_runtimes.items():
            cb_health = await self.circuit_breaker.async_get_health(name)
            health[name] = {
                "provider": name,
                "healthy": cb_health.healthy if hasattr(cb_health, 'healthy') else cb_health.state == CircuitState.CLOSED,
                "state": cb_health.state.value if hasattr(cb_health.state, 'value') else str(cb_health.state),
                "failures": cb_health.failures,
                "successes": cb_health.successes,
                "consecutive_failures": cb_health.consecutive_failures,
                "consecutive_successes": cb_health.consecutive_successes,
                "last_latency_ms": cb_health.last_latency_ms if hasattr(cb_health, 'last_latency_ms') else cb_health.latency_ms,
                "last_error": cb_health.last_error,
                "models": list(runtime.spec.models),
                "tier": runtime.spec.tier.value,
            }
        return health

    async def submit_feedback(self, event_id: str, rating: int, notes: str | None = None) -> None:
        """Submit user feedback for a telemetry event."""
        assert self.telemetry is not None, "telemetry must be set before submit_feedback()"
        await self.telemetry.submit_feedback(event_id, rating, notes)
