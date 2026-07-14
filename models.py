"""
hermes_routing/models.py — Internal data structures for Hermes Routing Plugin.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import httpx

from .contract import Policy, ProviderTier, Route


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ProviderHealth:
    """Runtime health state for a provider."""
    provider: str
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    successes: int = 0
    last_failure: float | None = None
    last_success: float | None = None
    last_latency_ms: int = 0
    last_status_code: int | None = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    last_error: str | None = None
    half_open_probes: int = 0
    healthy: bool = True
    latency_ms: float = 0.0
    last_check: float = field(default_factory=time.time)
    error: str | None = None

    @property
    def failure_rate(self) -> float:
        total = self.failures + self.successes
        return self.failures / total if total > 0 else 0.0


@dataclass
class ProviderRuntime:
    """Runtime state for a provider including circuit breaker."""
    spec: ProviderSpec
    health: ProviderHealth
    semaphore: asyncio.Semaphore = field(default_factory=lambda: __import__('asyncio').Semaphore(10))
    client: httpx.AsyncClient | None = None


@dataclass
class ProviderSpec:
    """Internal provider spec with runtime-computed fields."""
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
    headers: dict[str, str] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def api_key(self) -> str:
        import os
        return os.environ.get(self.api_key_env, "")


@dataclass
class RoutePolicyInternal:
    """Internal route policy with resolved defaults."""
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
class RouteRequestInternal:
    """Internal route request with resolved policy."""
    route: Route
    model: str | None
    messages: list[dict[str, Any]]
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    route_policy: RoutePolicyInternal | None = None
    request_id: str = field(default_factory=lambda: f"req_{int(time.time()*1000)}")
    timestamp: float = field(default_factory=time.time)


@dataclass
class RouteResponseInternal:
    """Internal route response with full metadata."""
    request_id: str
    provider: ProviderSpec
    model: str
    content: str
    usage: dict[str, int]
    latency_ms: int
    cost_usd: float
    finish_reason: str
    raw_response: dict
    hedge_triggered: bool = False
    fallback_used: bool = False
    circuit_open: bool = False
    timestamp: float = field(default_factory=time.time)
    error: str | None = None
    success: bool = True


@dataclass
class Decision:
    """Synchronous routing decision returned by ``Router.decide()``.

    Carries everything the caller (the Hermes plugin adapter) needs to
    rewrite an outgoing LLM request — without the router executing it.
    """
    provider: str
    model: str
    base_url: str
    api_key_env: str
    reason: str = ""
    score: float = 0.0
    # Phase 1: when True, the brain is an ``auto/`` alias and the concrete model
    # is intentionally left to the live endpoint (OmniRoute). The adapter should
    # stash the capability for budget/observability but NOT rewrite the model.
    auto_route: bool = False


@dataclass
class TelemetryRecord:
    """Telemetry record for storage."""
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
    metadata: dict[str, Any] | None
    feedback_rating: int | None = None
    feedback_notes: str | None = None

    @property
    def dt(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp)


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 30.0
    half_open_max_calls: int = 3
    # ── V2.1: sliding-window dimension (additive; coexists with count-based
    # threshold above). If 0/None the window dimension is disabled and the
    # breaker behaves exactly as before (backward compatible).
    window_seconds: float = 60.0
    window_failure_rate: float = 0.5   # open if >=50% of windowed calls failed
    window_min_calls: int = 10         # need at least this many windowed calls


@dataclass
class HedgingConfig:
    enabled: bool = False
    threshold_ms: int = 5000
    max_hedge_attempts: int = 1


@dataclass
class TelemetryConfig:
    enabled: bool = True
    db_path: str = "telemetry.db"
    retention_days: int = 30
    batch_size: int = 100
    flush_interval_seconds: float = 5.0


@dataclass
class ProviderPolicyConfig:
    data_collection: str = "deny"
    allow_fallbacks: bool = True
    sort_default: str = "throughput"


@dataclass
class LocalProviderConfig:
    enabled: bool = True
    base_url: str = "http://localhost:11434/v1"
    api_key_env: str = "OLLAMA_API_KEY"
    default_model: str = "llama3.2"
    models: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.models is None:
            self.models = ["llama3.2", "llama3.1", "mistral", "codellama"]


@dataclass
class BudgetConfig:
    daily_limit_usd: float = 10.0
    monthly_limit_usd: float = 100.0
    alert_threshold_pct: float = 0.8


@dataclass
class BrainConfig:
    """Phase 1 — logical capability brain (config-driven, additive).

    Maps a capability (e.g. ``coding``) to a primary model token plus optional
    fallbacks. Model tokens are either concrete ``provider/model`` strings or
    ``auto/...`` aliases that leave the model selection to the live endpoint.
    This is NOT part of the frozen contract — it is internal config.
    """
    capability: str = ""
    primary: str | None = None
    fallbacks: tuple[str, ...] = ()
    policy: str | None = None
    allow_cloud: bool | None = None


@dataclass
class ClassificationConfig:
    enabled: bool = True
    model: str = "local"
    threshold: float = 0.7
    fallback_route: Route = Route.CHAT


@dataclass
class RouterConfig:
    """Complete resolved router configuration."""
    openrouter_key: str
    routes: dict[str, RoutePolicyInternal]
    provider_policy: ProviderPolicyConfig
    circuit_breaker: CircuitBreakerConfig
    hedging: HedgingConfig
    telemetry: TelemetryConfig
    local: LocalProviderConfig
    budgets: dict[str, BudgetConfig]
    classification: ClassificationConfig
    providers: dict[str, ProviderSpec]
    policies: dict[str, Policy]
    route_names: list[str]
    # Phase 1 (additive): capability brains. Empty when `brains:` absent.
    brains: dict[str, BrainConfig] = field(default_factory=dict)
    chains: dict[str, list[str]] = field(default_factory=dict)

    def get_route_policy(self, route_name: str) -> RoutePolicyInternal:
        return self.routes.get(route_name, self.routes.get("chat", self.routes.get("default", RoutePolicyInternal(
            route=Route.CHAT, policy=Policy.BALANCED
        ))))

    def get_budget(self, route_name: str) -> BudgetConfig:
        return self.budgets.get(route_name, self.budgets.get("default", BudgetConfig()))


# ── OpenAI-compatible API Models ──────────────────────────────────────────────

@dataclass
class Message:
    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


@dataclass
class ChatCompletionRequest:
    model: str
    messages: list[Message]
    temperature: float | None = None
    top_p: float | None = None
    n: int = 1
    stream: bool = False
    stop: list[str] | str | None = None
    max_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    response_format: dict | None = None
    seed: int | None = None

    def model_dump(self, exclude_none: bool = True, mode: str = "python") -> dict:
        import dataclasses

        def _dump(v):
            if dataclasses.is_dataclass(v) and not isinstance(v, type):
                return dataclasses.asdict(v)
            if hasattr(v, "model_dump"):
                return v.model_dump()
            return v

        d: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if exclude_none and v is None:
                continue
            if isinstance(v, list):
                d[f.name] = [_dump(item) for item in v]
            elif isinstance(v, dict):
                d[f.name] = {k: _dump(val) for k, val in v.items()}
            else:
                d[f.name] = _dump(v)
        return d


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class StreamChoice:
    index: int
    delta: dict | None = None
    message: dict | None = None
    finish_reason: str | None = None

    def model_dump(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


@dataclass
class ChatCompletionResponse:
    id: str
    object: str
    created: int
    model: str
    choices: list[StreamChoice]
    usage: Usage | None = None
    system_fingerprint: str | None = None

    def model_dump(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def model_dump(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


@dataclass
class ErrorDetail:
    code: str
    message: str
    param: str | None = None
    type: str = "error"


@dataclass
class ProviderCallResult:
    """Result of a provider call."""
    provider: str
    model: str
    response: ChatCompletionResponse | None = None
    stream: AsyncIterator[StreamChoice] | None = None
    error: Exception | None = None
    latency_ms: float = 0.0
    tokens: TokenUsage | None = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)

    @property
    def success(self) -> bool:
        return self.error is None and (self.response is not None or self.stream is not None)


# Type alias for streaming
StreamChoice = StreamChoice
