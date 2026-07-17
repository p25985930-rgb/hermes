"""
hermes_routing — Hermes Agent Routing Plugin.
Policy-based LLM routing with circuit breakers, hedging, telemetry, and budgets.
"""
from __future__ import annotations

from .adapter import register as register  # Hermes plugin entry point (register(ctx))
from .capability_router import CapabilityRouter
from .circuit_breaker import CircuitBreaker, CircuitBreakerState, SyncCircuitBreaker
from .hedge import ADAPTIVE_DELAY_FAST, ADAPTIVE_DELAY_REASONING, HedgeExecutor, HedgeResult
from .watchdog import Watchdog, start_watchdog
from .classifier import ClassificationResult, Classifier
from .config import RouteConfig, get_config, reload_config
from .contract import (
    Policy,
    ProviderChoice,
    ProviderSpec,
    ProviderTier,
    Route,
    RoutePolicy,
    RouteRequest,
    RouteResponse,
    RouterPlugin,
    TelemetryEvent,
)
from .models import (
    BudgetConfig,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CircuitBreakerConfig,
    CircuitState,
    ClassificationConfig,
    ErrorDetail,
    HedgingConfig,
    LocalProviderConfig,
    Message,
    ProviderHealth,
    ProviderPolicyConfig,
    RoutePolicyInternal,
    RouterConfig,
    RouteRequestInternal,
    RouteResponseInternal,
    StreamChoice,
    TelemetryConfig,
    TelemetryRecord,
    TokenUsage,
    Usage,
    BrainConfig,
)
from .models import (
    ProviderSpec as InternalProviderSpec,
)
from .plugin import HermesRoutingPlugin, get_plugin, shutdown_plugin
from .provider_gateway import (
    ProviderAPIError,
    ProviderCallResult,
    ProviderGateway,
    ProviderGatewayError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from .router import BudgetTracker, Router, RoutingContext
from .router import ProviderChoice as RouterProviderChoice
from .telemetry import (
    TelemetryQuery,
    TelemetryStats,
    TelemetryStore,
    SyncTelemetry,
    get_telemetry_metrics,
    get_hedge_win_rate,
    create_telemetry_store,
)

__version__ = "5.1.0"

__all__ = [
    # Contract (frozen)
    "RouterPlugin",
    "Route",
    "RoutePolicy",
    "ProviderSpec",
    "ProviderTier",
    "Policy",
    "RouteRequest",
    "RouteResponse",
    "ProviderChoice",
    "TelemetryEvent",
    # Models (internal)
    "InternalProviderSpec",
    "ProviderHealth",
    "RoutePolicyInternal",
    "RouteRequestInternal",
    "RouteResponseInternal",
    "TelemetryRecord",
    "CircuitBreakerConfig",
    "HedgingConfig",
    "TelemetryConfig",
    "ProviderPolicyConfig",
    "LocalProviderConfig",
    "BudgetConfig",
    "ClassificationConfig",
    "RouterConfig",
    "CircuitState",
    "Message",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "StreamChoice",
    "Usage",
    "TokenUsage",
    "ErrorDetail",
    # Config
    "RouteConfig",
    "get_config",
    "reload_config",
    # Circuit Breaker
    "CircuitBreaker",
    "CircuitBreakerState",
    "SyncCircuitBreaker",
    # Hedge Executor (Phase 13, v3.6)
    "HedgeExecutor",
    "HedgeResult",
    "ADAPTIVE_DELAY_FAST",
    "ADAPTIVE_DELAY_REASONING",
    # Watchdog (Phase 7)
    "Watchdog",
    "start_watchdog",
    # Provider Gateway
    "ProviderGateway",
    "ProviderCallResult",
    "ProviderGatewayError",
    "ProviderAPIError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    # Telemetry
    "TelemetryStore",
    "TelemetryQuery",
    "TelemetryStats",
    "create_telemetry_store",
    # Classifier
    "Classifier",
    "ClassificationResult",
    # Router
    "Router",
    "BudgetTracker",
    "RouterProviderChoice",
    "RoutingContext",
    "CapabilityRouter",
    # Plugin
    "HermesRoutingPlugin",
    "get_plugin",
    "shutdown_plugin",
]
