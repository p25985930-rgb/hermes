"""
hermes_routing — Hermes Agent Routing Plugin.
Policy-based LLM routing with circuit breakers, hedging, telemetry, and budgets.
"""
from __future__ import annotations

from .contract import (
    RouterPlugin,
    Route,
    RoutePolicy,
    ProviderSpec,
    ProviderTier,
    Policy,
    RouteRequest,
    RouteResponse,
    ProviderChoice,
    TelemetryEvent,
)
from .models import (
    ProviderSpec as InternalProviderSpec,
    ProviderHealth,
    RoutePolicyInternal,
    RouteRequestInternal,
    RouteResponseInternal,
    TelemetryRecord,
    CircuitBreakerConfig,
    HedgingConfig,
    TelemetryConfig,
    ProviderPolicyConfig,
    LocalProviderConfig,
    BudgetConfig,
    ClassificationConfig,
    RouterConfig,
    CircuitState,
    Message,
    ChatCompletionRequest,
    ChatCompletionResponse,
    StreamChoice,
    Usage,
    TokenUsage,
    ErrorDetail,
)
from .config import RouteConfig, get_config, reload_config
from .circuit_breaker import CircuitBreaker, CircuitBreakerState, SyncCircuitBreaker
from .provider_gateway import ProviderGateway, ProviderCallResult, ProviderGatewayError, ProviderAPIError, ProviderTimeoutError, ProviderUnavailableError
from .telemetry import TelemetryStore, TelemetryQuery, TelemetryStats, create_telemetry_store
from .classifier import Classifier, ClassificationResult
from .router import Router, BudgetTracker, ProviderChoice as RouterProviderChoice, RoutingContext
from .plugin import HermesRoutingPlugin, get_plugin, shutdown_plugin

__version__ = "1.0.0"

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
    # Plugin
    "HermesRoutingPlugin",
    "get_plugin",
    "shutdown_plugin",
]