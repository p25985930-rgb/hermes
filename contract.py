"""
hermes_routing/contract.py — Frozen public contract for Hermes Routing Plugin.
DO NOT MODIFY. Changes require version bump and coordination.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .classifier import ClassificationResult


class Route(str, Enum):
    """Route categories for request routing."""
    CHAT = "chat"
    CODE = "code"
    REASONING = "reasoning"
    VISION = "vision"
    TOOL_USE = "tool_use"
    EMBEDDING = "embedding"
    LOCAL = "local"


class ProviderTier(str, Enum):
    """Provider tier classification."""
    FREE = "free"
    PAID = "paid"
    LOCAL = "local"


class Policy(str, Enum):
    """Routing policy strategies."""
    CHEAPEST = "cheapest"
    FASTEST = "fastest"
    BEST_QUALITY = "best_quality"
    THROUGHPUT = "throughput"
    COST_PER_TOKEN = "cost_per_token"
    LOCAL_FIRST = "local_first"
    BALANCED = "balanced"


class CircuitState(str, Enum):
    """Circuit breaker states."""
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ProviderSpec:
    """Provider specification (immutable config)."""
    name: str
    tier: ProviderTier
    base_url: str
    api_key_env: str
    models: tuple[str, ...]
    supports_streaming: bool = True
    supports_tools: bool = True
    supports_vision: bool = False
    max_context: int = 4096
    pricing_per_1k_in: float = 0.0
    pricing_per_1k_out: float = 0.0
    rpm_limit: int = 60
    tpm_limit: int = 100_000
    headers: dict[str, str] | None = None
    extra: dict[str, Any] | None = None


@dataclass
class RoutePolicy:
    """Routing policy for a route."""
    route: Route
    policy: Policy
    max_latency_ms: int | None = None
    max_cost_per_1k: float | None = None
    min_quality: float | None = None
    allow_fallback: bool = True
    preferred_tiers: tuple[ProviderTier, ...] = (ProviderTier.FREE, ProviderTier.PAID, ProviderTier.LOCAL)
    hedge: bool = False
    hedge_threshold_ms: int = 5000


@dataclass
class RouteRequest:
    """Incoming route request."""
    route: Route
    model: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict] | None = None
    stream: bool = False
    metadata: dict[str, Any] | None = None
    route_policy: RoutePolicy | None = None

    def __post_init__(self):
        if self.messages is None:
            self.messages = []


@dataclass
class ProviderChoice:
    """Selected provider with reasoning."""
    provider: ProviderSpec
    model: str
    estimated_latency_ms: int
    estimated_cost_per_1k: float
    quality_score: float
    reason: str


@dataclass
class RouteResponse:
    """Route response from provider."""
    provider: ProviderSpec
    model: str
    content: str
    usage: dict[str, int]
    latency_ms: int
    cost_usd: float
    finish_reason: str
    raw_response: dict[str, Any]
    hedge_triggered: bool = False
    fallback_used: bool = False
    circuit_open: bool = False


@dataclass
class TelemetryEvent:
    """Telemetry event for observability."""
    id: str
    timestamp: float
    route: Route
    provider: str
    model: str
    latency_ms: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    success: bool
    error: str | None
    policy: Policy
    hedge_triggered: bool
    fallback_used: bool
    circuit_open: bool
    metadata: dict[str, Any]


class RouterPlugin(ABC):
    """Plugin interface for Hermes Agent."""

    @abstractmethod
    async def initialize(self, config_path: str | None = None) -> None:
        """Initialize plugin with configuration."""
        ...

    @abstractmethod
    async def route(self, request: RouteRequest) -> RouteResponse:
        """Execute a routed request."""
        ...

    @abstractmethod
    def route_stream(self, request: RouteRequest) -> AsyncIterator[str]:
        """Stream a routed request."""
        ...

    @abstractmethod
    async def classify(self, messages: list[dict[str, Any]]) -> ClassificationResult:
        """Classify messages to a route."""
        ...

    @abstractmethod
    async def estimate_cost(self, route: Route, model: str, tokens_in: int, tokens_out: int) -> float:
        """Estimate cost for route/model/tokens."""
        ...

    @abstractmethod
    async def get_provider_health(self) -> dict[str, dict]:
        """Get health status for all providers."""
        ...

    @abstractmethod
    async def submit_feedback(self, event_id: str, rating: int, notes: str | None = None) -> None:
        """Submit user feedback for telemetry event."""
        ...

    @abstractmethod
    async def shutdown(self) -> None:
        """Graceful shutdown."""
        ...

    @property
    @abstractmethod
    def config(self) -> Any:
        """Current configuration."""
        ...

    @property
    @abstractmethod
    def telemetry(self) -> Any:
        """Telemetry store for queries."""
        ...
