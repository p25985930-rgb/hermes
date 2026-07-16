"""
hermes_routing/plugin.py — Main plugin entry point implementing RouterPlugin contract.
Orchestrates all components: config, gateway, router, circuit breaker, telemetry, classifier.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from .circuit_breaker import CircuitBreaker
from .classifier import ClassificationResult, Classifier
from .config import RouteConfig, get_config
from .contract import (
    ProviderSpec,
    Route,
    RouteRequest,
    RouteResponse,
    RouterPlugin,
)
from .capability_router import CapabilityRouter
from .models import (
    RoutePolicyInternal,
    RouterConfig,
    RouteRequestInternal,
    RouteResponseInternal,
)
from .provider_gateway import ProviderGateway
from .router import BudgetTracker, Router
from .telemetry import TelemetryStore, create_telemetry_store

log = logging.getLogger("hermes.routing.plugin")


class HermesRoutingPlugin(RouterPlugin):
    """
    Main Hermes Routing Plugin implementation.
    Implements the RouterPlugin contract for Hermes Agent integration.
    """

    def __init__(self):
        self._config: RouteConfig | None = None
        self._router_config: RouterConfig | None = None
        self._gateway: ProviderGateway | None = None
        self._circuit_breaker: CircuitBreaker | None = None
        self._telemetry: TelemetryStore | None = None
        self._router: Router | None = None
        self._classifier: Classifier | None = None
        self._budget: BudgetTracker | None = None
        self._capability_router: CapabilityRouter | None = None
        self._initialized = False
        self._shutdown_event = asyncio.Event()

    def _build_core(self) -> None:
        """Synchronously construct the non-IO components (gateway, circuit
        breaker, budget, router, classifier) so the decision oracle and the
        circuit-breaker feedback hooks are usable immediately — even when
        ``register()`` is invoked from within a running event loop where the
        async ``initialize()`` cannot be awaited inline.

        Telemetry (which requires an async store creation) is intentionally
        left for ``initialize()``; the decision path does not depend on it.
        """
        if self._router is not None:
            return
        if self._config is None:
            self._config = get_config()
        if self._router_config is None:
            self._router_config = self._config.build_router_config()

        self._gateway = ProviderGateway(timeout=60.0, max_connections=100, max_keepalive=20)
        self._circuit_breaker = CircuitBreaker(
            self._router_config.circuit_breaker,
            db_path=str(self._config.path.parent / "circuit_breaker.db"),
        )
        # Phase 19 (v4.1.0): restore persisted breaker state at startup so a
        # provider that was OPEN before a restart stays OPEN (its half-open
        # timeout clock is reset to process start). Driven via the shared
        # LoopOwner so it is safe from the sync/loop-less register() context.
        self._restore_breaker_state()
        self._budget = BudgetTracker(db_path=str(self._config.path.parent / "budgets.db"))
        self._router = Router(
            config=self._router_config,
            gateway=self._gateway,
            circuit_breaker=self._circuit_breaker,
            telemetry=self._telemetry,
            budget=self._budget,
        )
        self._classifier = Classifier(self._router_config.classification)
        self._capability_router = CapabilityRouter(
            brains=self._router_config.brains, router=self._router
        )

    def _restore_breaker_state(self) -> None:
        """Restore persisted CircuitBreaker state from SQLite at startup.

        Phase 19 (v4.1.0): guarantees a provider that was OPEN before a process
        restart stays OPEN afterwards (its half-open timeout clock is reset to
        process start). Safe from the sync/loop-less ``register()`` context
        because it drives the async restore through the shared ``LoopOwner``
        loop — the same single-loop pattern the watchdog/sync hooks use.
        Best-effort and never raises: a missing/corrupt DB must not break plugin
        registration.
        """
        cb = self._circuit_breaker
        if cb is None:
            return
        try:
            from .circuit_breaker import LoopOwner

            LoopOwner.instance().run(cb.restore_startup_state())
        except Exception as exc:  # pragma: no cover - defensive; never break startup
            log.warning("hermes-routing: breaker state restore skipped (non-fatal): %s", exc)

    async def initialize(self, config_path: str | None = None) -> None:
        """Initialize all plugin components."""
        if self._initialized:
            log.warning("Plugin already initialized")
            return

        log.info("Initializing Hermes Routing Plugin...")

        # Load configuration
        config_path_obj = Path(config_path) if config_path else None
        self._config = get_config(config_path_obj)
        self._router_config = self._config.build_router_config()

        # Build core (sync) components first so the decision oracle is ready
        # even before the async telemetry store is created.
        self._build_core()

        # Initialize components
        self._gateway = ProviderGateway(
            timeout=60.0,
            max_connections=100,
            max_keepalive=20,
        )

        self._circuit_breaker = CircuitBreaker(
            self._router_config.circuit_breaker,
            db_path=str(self._config.path.parent / "circuit_breaker.db"),
        )
        # Phase 19 (v4.1.0): restore persisted breaker state at startup.
        self._restore_breaker_state()

        self._telemetry = await create_telemetry_store(self._router_config.telemetry)

        self._budget = BudgetTracker(
            db_path=str(self._config.path.parent / "budgets.db")
        )

        self._router = Router(
            config=self._router_config,
            gateway=self._gateway,
            circuit_breaker=self._circuit_breaker,
            telemetry=self._telemetry,
            budget=self._budget,
        )

        self._classifier = Classifier(self._router_config.classification)
        self._capability_router = CapabilityRouter(
            brains=self._router_config.brains, router=self._router
        )

        self._initialized = True
        log.info("Hermes Routing Plugin initialized successfully")

    async def route(self, request: RouteRequest) -> RouteResponse:
        """Execute a routed request with full policy, hedging, fallback, circuit breaker."""
        if not self._initialized:
            await self.initialize()

        # Convert contract request to internal request
        internal_request = self._convert_request(request)
        router = self._router
        assert router is not None, "Router not initialized"

        # Execute routing
        response = await router.route(internal_request)

        # Convert internal response to contract response
        return self._convert_response(response)

    async def route_stream(self, request: RouteRequest) -> AsyncIterator[str]:
        """Stream a routed request."""
        if not self._initialized:
            await self.initialize()

        internal_request = self._convert_request(request)
        router = self._router
        assert router is not None, "Router not initialized"
        async for chunk in router.route_stream(internal_request):
            yield chunk

    async def classify(self, messages: list[dict[str, Any]]) -> ClassificationResult:
        """Classify incoming messages to a Route."""
        if not self._initialized:
            await self.initialize()

        classifier = self._classifier
        assert classifier is not None, "Classifier not initialized"
        return await classifier.async_classify(messages)

    async def estimate_cost(self, route: Route, model: str, tokens_in: int, tokens_out: int) -> float:
        """Estimate cost for a route/model/token combination."""
        if not self._initialized:
            await self.initialize()

        router = self._router
        assert router is not None, "Router not initialized"
        return await router.estimate_cost(route, model, tokens_in, tokens_out)

    async def get_provider_health(self) -> dict[str, dict]:
        """Return health status for all configured providers."""
        if not self._initialized:
            await self.initialize()

        router = self._router
        assert router is not None, "Router not initialized"
        return await router.get_provider_health()

    async def submit_feedback(self, event_id: str, rating: int, notes: str | None = None) -> None:
        """Submit user feedback for a telemetry event."""
        if not self._initialized:
            await self.initialize()

        router = self._router
        assert router is not None, "Router not initialized"
        await router.submit_feedback(event_id, rating, notes)

    async def shutdown(self) -> None:
        """Graceful shutdown: flush telemetry, close connections."""
        if not self._initialized:
            return

        log.info("Shutting down Hermes Routing Plugin...")

        if self._telemetry:
            await self._telemetry.stop()

        if self._gateway:
            await self._gateway.close()

        # Release SQLite handles so files are not left locked (important on
        # Windows, where an open handle blocks deletion / cleanup).
        if self._budget:
            await self._budget.close()
        if self._circuit_breaker:
            await self._circuit_breaker.close()

        self._initialized = False
        self._shutdown_event.set()
        log.info("Hermes Routing Plugin shutdown complete")

    @property
    def config(self) -> Any:
        """Return current config (router.yaml merged with env)."""
        if not self._initialized:
            # Return raw config for inspection
            return self._config
        return self._router_config

    @property
    def telemetry(self) -> Any:
        """Return telemetry store for queries/export."""
        return self._telemetry

    # ── Internal conversion methods ──────────────────────────────────────────

    def _convert_request(self, request: RouteRequest) -> RouteRequestInternal:
        """Convert contract RouteRequest to internal RouteRequestInternal."""
        # Get route policy
        route_name = request.route.value if hasattr(request.route, 'value') else str(request.route)
        router_config = self._router_config
        assert router_config is not None, "Router config not initialized"
        route_policy = router_config.get_route_policy(route_name)

        # Convert RoutePolicy to RoutePolicyInternal if provided
        policy_internal = None
        if request.route_policy:
            policy_internal = RoutePolicyInternal(
                route=request.route_policy.route,
                policy=request.route_policy.policy,
                max_latency_ms=request.route_policy.max_latency_ms,
                max_cost_per_1k=request.route_policy.max_cost_per_1k,
                min_quality=request.route_policy.min_quality,
                allow_fallback=request.route_policy.allow_fallback,
                preferred_tiers=request.route_policy.preferred_tiers,
                hedge=request.route_policy.hedge,
                hedge_threshold_ms=request.route_policy.hedge_threshold_ms,
            )

        return RouteRequestInternal(
            route=request.route,
            model=request.model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            tools=request.tools,
            stream=request.stream,
            metadata=request.metadata or {},
            route_policy=policy_internal or route_policy,
        )

    def _convert_response(self, response: RouteResponseInternal) -> RouteResponse:
        """Convert internal RouteResponseInternal to contract RouteResponse."""

        # Convert internal provider spec to contract provider spec
        provider_spec = ProviderSpec(
            name=response.provider.name,
            tier=response.provider.tier,
            base_url=response.provider.base_url,
            api_key_env=response.provider.api_key_env,
            models=response.provider.models,
            supports_streaming=response.provider.supports_streaming,
            supports_tools=response.provider.supports_tools,
            supports_vision=response.provider.supports_vision,
            max_context=response.provider.max_context,
            pricing_per_1k_in=response.provider.pricing_per_1k_in,
            pricing_per_1k_out=response.provider.pricing_per_1k_out,
            rpm_limit=response.provider.rpm_limit,
            tpm_limit=response.provider.tpm_limit,
            headers=response.provider.headers,
            extra=response.provider.extra,
        )

        return RouteResponse(
            provider=provider_spec,
            model=response.model,
            content=response.content,
            usage=response.usage,
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
            finish_reason=response.finish_reason,
            raw_response=response.raw_response,
            hedge_triggered=response.hedge_triggered,
            fallback_used=response.fallback_used,
            circuit_open=response.circuit_open,
        )


# Global plugin instance for Hermes integration
_plugin_instance: HermesRoutingPlugin | None = None


async def get_plugin(config_path: str | None = None) -> HermesRoutingPlugin:
    """Get or create global plugin instance."""
    global _plugin_instance
    if _plugin_instance is None:
        _plugin_instance = HermesRoutingPlugin()
        await _plugin_instance.initialize(config_path)
    return _plugin_instance


async def shutdown_plugin() -> None:
    """Shutdown global plugin instance."""
    global _plugin_instance
    if _plugin_instance:
        await _plugin_instance.shutdown()
        _plugin_instance = None


# For direct usage
if __name__ == "__main__":

    async def main():
        plugin = await get_plugin()
        # Example usage
        health = await plugin.get_provider_health()
        print("Provider health:", health)
        await shutdown_plugin()

    asyncio.run(main())
