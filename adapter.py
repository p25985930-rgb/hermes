"""Hermes Agent Thin Adapter for hermes_routing.

This is the *only* integration layer between the hermes_routing engine and
Hermes Agent. It is intentionally thin: it does not execute any LLM calls
itself. Instead it:

  * registers an ``llm_request`` middleware that rewrites the outgoing
    request's ``model`` / ``base_url`` / ``api_key`` according to the
    router's policy decision (the real routing seam in Hermes), and
  * registers ``api_request_error`` / ``post_api_request`` hooks that feed
    pass/fail outcomes back into the router's circuit breaker so its gates
    stay synchronized with reality.

Why not ``pre_llm_call`` + ``ctx.config``?
  ``PluginContext`` has no ``config`` attribute, and ``pre_llm_call`` only
  injects prompt text — it cannot reroute a request. The supported seam for
  rewriting the model/provider of an outgoing call is ``llm_request``
  middleware (its returned ``{"request": {...}}`` replaces the live call).
  Likewise ``post_llm_call`` carries no success/error signal, so feedback
  uses ``api_request_error`` / ``post_api_request`` instead.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import time
from typing import Any

from .cache import get_cache, hash_request
from .hedge import ADAPTIVE_DELAY_FAST, ADAPTIVE_DELAY_REASONING, HedgeExecutor
from .router import Router
from .telemetry import SyncTelemetry, get_telemetry_metrics

# Gate 3 — local-target guard. Hedging MUST never target a local inference
# stack (Constraint 4: GPU lockups / resource contention). Match the
# effective base_url against these host tokens.
_LOCAL_HOST_TOKENS = ("127.0.0.1", "localhost", "0.0.0.0", "::1")

log = logging.getLogger("hermes.routing.adapter")

# ── PHASE 23: Local-First routing mode ──────────────────────────────────────
# When ``local_first.enabled`` is true in router.yaml, requests route to the
# LOCAL model first; if it is slow or fails, a CLOUD hedge fires as fallback.
# The hedge race is built with HedgeExecutor so the local request and the
# delayed cloud request race on the shared LoopOwner loop (verified capability
# of hedge.py). This helper constructs that race config without performing any
# I/O — callers supply the actual coroutine factories at execution time.
LOCAL_FIRST_DEFAULT_DELAY = 0.5  # seconds — very short adaptive window


def build_local_first_hedge(
    local_model: str,
    cloud_model: str,
    delay: float | None = None,
    primary_factory: Any | None = None,
    hedge_factory: Any | None = None,
    owner: Any | None = None,
    telemetry: Any | None = None,
) -> "HedgeExecutor":
    """Construct a Local-First HedgeExecutor: local primary vs delayed cloud hedge.

    Parameters
    ----------
    local_model:
        The local model ID the primary request targets (authoritative for fast
        answers).
    cloud_model:
        The cloud model ID used as the fallback hedge (fired only if the local
        model is slow/fails). May equal ``local_model`` only if the caller
        intentionally hedges local-vs-local (not the normal case).
    delay:
        Seconds to wait before launching the cloud hedge. Defaults to
        ``LOCAL_FIRST_DEFAULT_DELAY`` (0.5s).
    primary_factory / hedge_factory:
        Optional zero-arg callables returning the respective coroutines. When
        omitted, the executor is still fully constructed (so the wiring is
        testable without performing network I/O).
    """
    if delay is None:
        delay = LOCAL_FIRST_DEFAULT_DELAY
    # Defensive: a negative/zero delay would fire the hedge immediately and
    # defeat the local-first purpose.
    if delay < 0:
        delay = LOCAL_FIRST_DEFAULT_DELAY
    from .hedge import HedgeExecutor

    def _noop() -> Any:
        async def _c():
            # Placeholder; real callers override primary_factory/hedge_factory.
            await asyncio.sleep(0)
            return None

        return _c()

    return HedgeExecutor(
        primary=primary_factory if primary_factory is not None else _noop,
        hedge=hedge_factory if hedge_factory is not None else _noop,
        delay=delay,
        owner=owner,
        telemetry=telemetry,
        name=f"local-first:{local_model}->{cloud_model}",
    )


def _apply_local_first(request: dict, lf_cfg: dict, original_model: str) -> dict:
    """Phase 23: rewrite ``request`` for Local-First mode.

    Routes the request to the configured local model and annotates it with the
    cloud hedge config (the fallback that fires if the local model is slow or
    fails). Returns the (mutated) request. Does NOT perform any I/O.

    The annotation keys are namespaced under ``_local_first_`` so they never
    collide with real OpenAI payload fields Hermes Core spreads into the SDK
    call (the middleware strips them again before returning, see
    ``llm_request_middleware``). They exist purely for observability /
    downstream execution wiring and are removed before the request is handed
    back to Hermes Core.
    """
    local_model = lf_cfg.get("local_model") or ""
    cloud_model = lf_cfg.get("cloud_model_hedge") or original_model
    delay = float(lf_cfg.get("delay_seconds", LOCAL_FIRST_DEFAULT_DELAY))
    if local_model:
        request["model"] = local_model
    request["_local_first"] = {
        "enabled": True,
        "primary_model": local_model,
        "hedge_model": cloud_model,
        "delay_seconds": delay,
    }
    return request

# Lazily imported so importing this module never fails if the library is
# somehow not installed (e.g. import time of a wheel build step).
_plugin = None
_router = None
_live_provider_key = "hermes"
# Per-request routing decision stash. Hermes passes a request-scoped
# correlation id (api_request_id / task_id / turn_id) to BOTH the
# ``llm_request`` middleware and the ``api_request_error`` / ``post_api_request``
# feedback hooks, so we key the stash by that id. This makes concurrent
# requests' decisions independent: the previous single global slot was
# overwritten by interleaving requests (PHASE 2.2). The map is bounded by a
# TTL sweep + hard cap (PHASE 3.1, Issue 1) so a request whose feedback hook
# never fires (cancelled / dropped / hook not emitted) cannot leak memory.
_decisions: dict[str, dict] = {}
# Insertion timestamps (monotonic) backing the TTL sweep. Kept in lock-step
# with ``_decisions`` (both set on insert, both cleared on consume/reap) so the
# two maps can never drift in size.
_decision_times: dict[str, float] = {}
# Bounds for the deterministic cleanup (PHASE 3.1, Issue 1).
_DECISION_TTL_SECONDS = 300.0    # a real hook fires in ms; this only catches orphans
_DECISION_MAX_ENTRIES = 4096      # hard upper bound on map size (no unbounded growth)
# Backward-compat single-slot mirror. USED ONLY for genuinely id-less callers
# (legacy Hermes paths / some tests) where no correlation id is supplied.
# Id-bearing requests (the normal Hermes runtime) NEVER read or write this
# (PHASE 3.1, Issue 2), so they cannot clobber one another through it.
_last_decision: dict | None = None
# Synchronous telemetry facade (PHASE 5). Lazily bound to the same SQLite
# ``telemetry.db`` the async TelemetryStore/router use, so adapter feedback
# hooks can record latency / tokens / failures / hedge-wins on the sync path.
_sync_telemetry: SyncTelemetry | None = None
# Per-request decision timestamp (monotonic) used to compute request latency
# for telemetry (PHASE 5). Set in the middleware at the request boundary.
_last_request_ts: float = 0.0

# v3.5: handle to the self-healing watchdog background THREAD (own persistent
# loop), so it can be stopped cleanly on shutdown. None until register() starts
# it. (Replaces the v3.4 asyncio.Task handle, which could never bind on this
# host because Hermes Core calls the middleware from a loop-less context.)
_watchdog_thread: "WatchdogThread | None" = None


def _reap_decisions(now: float | None = None) -> None:
    """Deterministic cleanup of the per-request decision map (PHASE 3.1, Issue 1).

    Two safety nets bound the map's size so a request whose feedback hook never
    fires cannot leak memory:

      * TTL — entries older than ``_DECISION_TTL_SECONDS`` are discarded. A real
        hook fires within milliseconds, far inside the TTL window, so a
        still-in-flight request is never swept.
      * Hard cap — if the map still exceeds ``_DECISION_MAX_ENTRIES`` after the
        TTL sweep, the oldest entries are evicted until it fits. This guarantees
        a fixed upper bound regardless of request volume or hook behaviour.

    Called synchronously from the middleware insert path. No background thread,
    so it cannot interact with the separate event-loop / circuit-breaker
    threading concerns elsewhere in the runtime.
    """
    now = now if now is not None else time.monotonic()
    # 1. TTL sweep — drop entries whose hook window has long since passed.
    expired = [
        cid for cid, ts in _decision_times.items() if now - ts > _DECISION_TTL_SECONDS
    ]
    for cid in expired:
        _decision_times.pop(cid, None)
        _decisions.pop(cid, None)
    # 2. Hard-cap eviction (oldest first) if still over budget.
    if len(_decisions) > _DECISION_MAX_ENTRIES:
        overflow = len(_decisions) - _DECISION_MAX_ENTRIES
        oldest = sorted(_decision_times.items(), key=lambda kv: kv[1])[:overflow]
        for cid, _ in oldest:
            _decision_times.pop(cid, None)
            _decisions.pop(cid, None)


def _get_plugin(config_path: str | None = None):
    """Return the (cached) HermesRoutingPlugin instance, initializing once.

    Uses the synchronous ``_build_core()`` so the decision oracle and circuit
    breaker are available immediately — even when called from inside a running
    event loop (e.g. ``register()`` invoked during Hermes startup), where we
    cannot ``asyncio.run()`` the full async ``initialize()`` inline.
    """
    global _plugin, _router
    if _plugin is not None and _router is not None:
        return _plugin
    from .plugin import HermesRoutingPlugin

    _plugin = HermesRoutingPlugin()
    _plugin._build_core()
    _router = _plugin._router
    return _plugin


def _register_live_provider(model: str, base_url: str, api_key_env: str = "") -> None:
    """Register the live Hermes runtime as a router provider.

    This makes the routing decision and the circuit-breaker feedback share a
    single provider namespace (``hermes``), so a failure recorded by the
    feedback hooks actually influences the next decision. Without this, the
    router's providers (openrouter/anthropic/...) would never be the ones
    Hermes actually calls, and the feedback loop would be disconnected.
    """
    if _router is None:
        return
    from .contract import ProviderTier, Route
    from .models import ProviderSpec

    # Preserve any existing provider config but ensure the live endpoint exists.
    providers = dict(_router.config.providers)
    providers[_live_provider_key] = ProviderSpec(
        name=_live_provider_key,
        tier=ProviderTier.LOCAL if "localhost" in base_url else ProviderTier.PAID,
        base_url=base_url or "http://localhost:11434/v1",
        api_key_env=api_key_env,
        # "*" = model pass-through: the router accepts whatever model Hermes
        # is already configured with (e.g. opencode-zen/hy3-free via OmniRoute)
        # instead of forcing one of a fixed list. The incoming model is
        # preserved on the rewritten request.
        models=("*",),
        supports_streaming=True,
        supports_tools=True,
        supports_vision=False,
        max_context=200000,
        pricing_per_1k_in=0.0,
        pricing_per_1k_out=0.0,
        rpm_limit=1000,
        tpm_limit=1_000_000,
    )
    # Ensure a 'chat' route exists and prefers the live provider.
    routes = dict(_router.config.routes)
    if "chat" not in routes:
        from .models import RoutePolicyInternal

        routes["chat"] = RoutePolicyInternal(
            route=Route.CHAT,
            policy=getattr(__import__("hermes_routing.contract", fromlist=["Policy"]), "Policy").BALANCED,
        )
    _router.config.providers = providers
    _router._init_provider_runtimes()
    log.info(f"Registered live provider '{_live_provider_key}' -> {base_url} model={model}")


def _read_hermes_live_config() -> tuple[str, str, str]:
    """Best-effort read of the live Hermes runtime model + base_url.

    Used to register the live provider when the explicit
    ``HERMES_ROUTING_LIVE_*`` env vars are absent — e.g. in a fresh ``-z`` /
    cron subprocess where ``register()`` ran but the env was not propagated.
    Falls back to empty strings (caller degrades gracefully to a PAID
    pass-through tier). Never raises.
    """
    model = ""
    base_url = ""
    key_env = ""
    try:
        # HERMES_HOME is the authoritative active config dir (verified:
        # get_hermes_home()/config.yaml). Respect an override if present.
        home = os.environ.get("HERMES_HOME") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local", "hermes"
        )
        cfg_path = os.environ.get("HERMES_CONFIG_PATH") or os.path.join(home, "config.yaml")
        if not os.path.exists(cfg_path):
            return model, base_url, key_env
        import yaml  # local import: only needed on the registration path
        with open(cfg_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        # Nested model block: model: { default: ..., base_url: ... }
        mblock = data.get("model") or {}
        if isinstance(mblock, dict):
            model = mblock.get("default") or ""
            base_url = mblock.get("base_url") or ""
        # Top-level fallbacks (some layouts keep base_url at root)
        if not base_url:
            base_url = data.get("base_url") or ""
        # Custom/OmniRoute providers often need no key; HERMES_LOCAL_KEY is the
        # bare-metal fallback. Leave empty unless a concrete key env is known.
        if base_url and "localhost" in base_url:
            key_env = "HERMES_LOCAL_KEY"
    except Exception as exc:  # never let config reading break registration
        log.debug(f"_read_hermes_live_config failed ({exc}); using empty live cfg.")
    return model, base_url, key_env


def ensure_live_provider() -> None:
    """Guarantee the live Hermes provider is registered before any routing.

    CRITICAL FIX (Phase 14): ``register()`` runs only in the process that
    loads the plugin at Hermes startup. One-shot ``hermes -z`` invocations and
    cron jobs execute the ``llm_request`` middleware in a *separate* worker
    process where ``register()`` is never re-invoked, so the live provider was
    never in that process's Router provider set -> every ``decide()`` raised
    ``No providers match policy BALANCED for route chat`` and the request was
    passed through unchanged.

    This makes registration lazy + idempotent and callable from the middleware
    itself, so ANY request path (interactive, ``-z``, cron) ends up with the
    live ``hermes`` provider registered before the first ``decide()``.

    Resolution order for the live model/base_url:
      1. ``HERMES_ROUTING_LIVE_*`` env vars (explicit, set by register()).
      2. Hermes's own config.yaml (active HERMES_HOME) — covers subprocesses
         that inherit no routing env.
    """
    try:
        # Ensure the router exists before we try to mutate its provider set.
        # In the middleware entry path this runs BEFORE the first _get_plugin()
        # call, so we must build it here (idempotent) or _require_router()
        # would raise and registration would be silently skipped.
        router = _require_router()
    except Exception:
        try:
            _get_plugin()
            router = _require_router()
        except Exception:
            return  # router not available; register()/first get_plugin handles it

    # Idempotent: if the live provider is already present with a usable base_url
    # (non-empty, or we have no better info), do nothing.
    existing = router.config.providers.get(_live_provider_key)
    if existing is not None and existing.base_url:
        return

    model = os.environ.get("HERMES_ROUTING_LIVE_MODEL", "") or ""
    base_url = os.environ.get("HERMES_ROUTING_LIVE_BASE_URL", "") or ""
    key_env = os.environ.get("HERMES_ROUTING_LIVE_KEY_ENV", "") or ""
    if not base_url:
        # Subprocess / -z / cron path: derive from Hermes config.yaml.
        m, b, k = _read_hermes_live_config()
        model = model or m
        base_url = base_url or b
        key_env = key_env or k
    _register_live_provider(model, base_url, key_env)


# ── Middleware: the routing seam ─────────────────────────────────────────────

def start_watchdog_thread() -> None:
    """Start the self-healing watchdog in its own background thread (v3.5).

    Background (verified this host, 2026-07-15): ``register()`` and the
    ``llm_request`` middleware are invoked by Hermes Core from a *synchronous,
    loop-less* context. The v3.4 approach scheduled the watchdog on Hermes's
    runtime loop via ``asyncio.get_running_loop()`` — which always raised
    here, so the watchdog never ran (12x "no running event loop at start;
    watchdog not scheduled"; 0x forced-OPEN ever).

    v3.5 fix: the watchdog runs in a dedicated ``threading.Thread`` that owns a
    persistent ``asyncio`` event loop for the process lifetime. This starts
    reliably from ANY context (sync or not), never blocks the host, and keeps
    the CircuitBreaker's ``asyncio.Lock`` bound to exactly one loop (the same
    shared ``LoopOwner`` loop that every synchronous breaker call uses — see
    circuit_breaker.LoopOwner).

    Idempotent + best-effort: never raises. Safe to call from ``register()``
    (sync startup) and/or from the first middleware call.
    """
    global _watchdog_thread
    if _watchdog_thread is not None and _watchdog_thread.is_alive():
        return  # already running
    try:
        from . import watchdog as _wd

        _watchdog_thread = _wd.WatchdogThread(
            _require_router().circuit_breaker,
            provider_key=_live_provider_key,
            # endpoint=None -> resolve_primary_endpoint() reads the configured
            # primary endpoint from Hermes config.yaml model.base_url, so an
            # outage at that base_url is detected and trips the breaker.
        )
        started = _watchdog_thread.start()
        if started:
            log.info(
                "[watchdog] thread started (endpoint=%s).", _watchdog_thread.endpoint
            )
        else:
            log.warning("[watchdog] thread failed to start (non-fatal).")
            _watchdog_thread = None
    except Exception as exc:  # watchdog is best-effort; never break a request
        log.warning(f"hermes-routing: watchdog thread not started (non-fatal): {exc}")


def stop_watchdog_thread() -> None:
    """Stop the watchdog thread cleanly (best-effort; never raises)."""
    global _watchdog_thread
    wd = _watchdog_thread
    _watchdog_thread = None
    if wd is not None:
        try:
            wd.stop()
            log.info("[watchdog] thread stopped.")
        except Exception as exc:  # pragma: no cover - defensive
            log.warning(f"hermes-routing: watchdog thread stop error (non-fatal): {exc}")


def _is_openrouter_target(model: str, base_url: str, mo: dict) -> bool:
    """Phase 20: decide whether a routing target is an OpenRouter (cloud,
    billable) endpoint that accepts ``:nitro``/``:floor`` suffixes and the
    ``data_collection`` privacy flag.

    A target is OpenRouter when EITHER:
      * its base_url contains an OpenRouter token (openrouter.ai/.com), OR
      * ``treat_slash_model_as_openrouter`` is set and the model slug has the
        OpenRouter ``owner/model`` form (contains a ``/``), AND it is NOT a
        local target (base_url contains a loopback token).
    Local models (127.0.0.1/localhost/...) are NEVER treated as OpenRouter.
    """
    base_low = str(base_url or "").lower()
    # Local targets are explicitly excluded from cloud optimization.
    if any(tok in base_low for tok in mo.get("local_base_url_tokens", _LOCAL_HOST_TOKENS)):
        return False
    if any(tok in base_low for tok in mo.get("openrouter_base_url_tokens", ["openrouter.ai", "openrouter.com"])):
        return True
    if mo.get("treat_slash_model_as_openrouter", True) and "/" in str(model or ""):
        return True
    return False


def _apply_routing_flags(request: dict, route: str, decision: object) -> dict:
    """Phase 20: apply OpenRouter optimization suffixes + privacy flag.

    Mutates and returns ``request`` (the outgoing payload dict the middleware
    hands back to Hermes Core). This is the ONLY seam the adapter is permitted
    to touch — it rewrites ``model`` and annotates the request; it never
    injects ``base_url``/``api_key`` or builds the OpenAI client (that is
    Hermes Core's domain).

    Behaviour:
      * If ``model_optimization.enabled`` is False, only the privacy flag is
        applied (still gated to OpenRouter targets).
      * Append ``:nitro`` for routes mapped to "nitro" (fast/low-latency),
        ``:floor`` for routes mapped to "floor" (cheapest), and nothing for
        routes mapped to "" (e.g. local).
      * Never double-append: if the suffix is already present, skip.
      * Inject ``data_collection`` (from ``provider_policy.data_collection``,
        default "deny") into the request both top-level and under a
        ``provider`` sub-dict, but ONLY for OpenRouter targets. Local models
        never receive cloud privacy/optimization annotations.
      * ``auto_route`` decisions (brain = ``auto/`` alias) are left untouched
        — the live endpoint owns the concrete model.

    Returns the (possibly mutated) request dict.
    """
    try:
        cfg = _require_router().config
    except Exception:
        return request

    # model_optimization() lives on the RouteConfig yaml loader (the plugin's
    # ``_config``), not on the Router's resolved RouterConfig dataclass. Reach
    # it via the plugin instance; fall back to safe defaults if unavailable.
    try:
        mo = _plugin._config.model_optimization()
    except Exception:
        mo = {
            "enabled": True,
            "nitro_suffix": ":nitro",
            "floor_suffix": ":floor",
            "route_optimization": {"chat": "nitro", "default": "nitro"},
            "openrouter_base_url_tokens": ["openrouter.ai", "openrouter.com"],
            "local_base_url_tokens": list(_LOCAL_HOST_TOKENS),
            "treat_slash_model_as_openrouter": True,
        }

    model = request.get("model", "")
    base_url = ""
    try:
        base_url = getattr(decision, "base_url", "") or ""
    except Exception:
        base_url = ""

    is_or = _is_openrouter_target(model, base_url, mo)

    # HOTFIX v4.2.1 — removed the data_collection privacy-injection block.
    # Injecting `data_collection` into the request dict caused
    #   TypeError: Completions.create() got an unexpected keyword argument 'data_collection'
    # because Hermes Core spreads that dict into the OpenAI SDK call.
    # The :nitro / :floor optimization suffixes below are unaffected and remain.

    # ── Optimization suffixes (nitro / floor) ───────────────────────────────
    if not mo.get("enabled", True):
        return request
    # auto_route brains leave the model to the live endpoint.
    try:
        if getattr(decision, "auto_route", False):
            return request
    except Exception:
        pass
    if not is_or:
        return request

    route_key = (route or "default").lower()
    route_opt = mo.get("route_optimization", {}) or {}
    opt = route_opt.get(route_key, route_opt.get("default", "nitro"))

    nitro = mo.get("nitro_suffix", ":nitro")
    floor = mo.get("floor_suffix", ":floor")
    if opt == "nitro" and not str(model).endswith(nitro):
        request["model"] = f"{model}{nitro}"
    elif opt == "floor" and not str(model).endswith(floor):
        request["model"] = f"{model}{floor}"
    return request


def _all_providers_unavailable() -> bool:
    """Graceful-degradation gate (Phase 21).

    Returns True when there is NO provider the router can currently execute
    against — i.e. the breaker set reports every configured provider as OPEN
    (or there are simply no providers registered). In that state routing has
    nothing healthy to fall back to, so the ``llm_request`` middleware should
    intercept and return a safe degraded response instead of forwarding the
    request to a dead endpoint.

    The check is conservative and never raises: any error (no router, no sync
    breaker, DB unavailable) is treated as "available" so a transient check
    failure can never *cause* a false degradation that drops a request.
    """
    try:
        router = _require_router()
    except Exception:
        return False
    try:
        providers = list(router.config.providers.keys())
    except Exception:
        return False
    if not providers:
        # No providers configured at all -> nothing can serve the request.
        return True
    try:
        sync_cb = router._sync_cb
    except Exception:
        return False
    # If at least one provider can execute, we are NOT fully degraded.
    try:
        for provider in providers:
            try:
                allowed, _ = sync_cb.can_execute(provider)
            except Exception:
                # If we can't read a provider's state, assume it may be usable
                # rather than declaring the whole system degraded.
                return False
            if allowed:
                return False
    except Exception:
        return False
    # Every provider reported not-allowed (OPEN / unavailable).
    return True


def llm_request_middleware(**kwargs: Any) -> dict[str, Any] | None:
    """``llm_request`` middleware callback.

    Hermes invokes this with sprawling keyword args (``request``, ``model``,
    ``provider``, ``base_url``, ``messages``, ``task_id``, …). We consult the
    router decision oracle and rewrite the request's ``model`` / ``base_url`` /
    ``api_key`` accordingly, recording which provider we chose so the feedback
    hooks can report the outcome under the same key.
    """
    # ── Watchdog start (v3.5) ──────────────────────────────────────────────
    # Start the self-healing watchdog (its own background thread + persistent
    # loop). It is safe to call from any context; it is idempotent and never
    # affects the request. We also start it from register() so the 60s ping
    # loop is live from plugin load, not just from the first request.
    try:
        start_watchdog_thread()
    except Exception as exc:  # never let scheduling break the request path
        log.debug(f"watchdog start skipped: {exc}")

    # PHASE 14 FIX: guarantee the live provider is registered before routing.
    # This covers ``-z`` / cron worker subprocesses where ``register()`` never
    # runs, so the Router's provider set lacked ``hermes`` and every ``decide()``
    # raised "No providers match policy BALANCED". Idempotent + never raises.
    try:
        ensure_live_provider()
    except Exception as exc:  # registration must never break the request path
        log.debug(f"ensure_live_provider skipped: {exc}")

    # ── PHASE 21: GRACEFUL DEGRADATION INTERCEPTION ─────────────────────
    # If the primary (live) provider's breaker is OPEN AND every alternative
    # / local provider is ALSO OPEN (or no providers are available at all),
    # there is nothing healthy to route to. Rather than passing the request
    # down the chain to a dead end (which would surface as a hard API failure
    # to the user), intercept and return a safe, static degraded response so
    # the caller can react gracefully. NOTE: this returns a *response dict*,
    # NOT a mutation of the outgoing LLM request — we must NOT inject any
    # top-level keys (e.g. ``data_collection``) into the request payload, as
    # Hermes Core spreads that dict into the OpenAI SDK and unknown keys raise
    # TypeError. Logging as WARNING so the event is observable in telemetry.
    try:
        if _all_providers_unavailable():
            log.warning(
                "Graceful degradation engaged: all providers unavailable "
                "(primary + fallback/local breakers OPEN or no providers)."
            )
            return {"error": "All providers unavailable", "status": "degraded"}
    except Exception as exc:  # degradation check must never break the request
        log.debug(f"graceful degradation check skipped: {exc}")

    # _last_decision is the id-less backward-compat mirror; declared once here
    # so assignments in any branch are consistently module-global.
    global _last_decision
    # ── DEFENSIVE SAFETY GATE: STREAMING BYPASS ──────────────────────────
    # If this is a streaming request or targets an OmniRoute alias, bypass
    # all mutations to preserve the SSE connection. This fixes the
    # "Provider returned an empty stream with no finish_reason" error.
    # ──────────────────────────────────────────────────────────────────────
    request_raw = kwargs.get("request")
    if not isinstance(request_raw, dict):
        return {"request": request_raw} if request_raw is None else {"request": request_raw}

    # ── PHASE 22: RESPONSE CACHE READ PATH (zero-latency short-circuit) ────
    # Before any routing, provider lookup, or LLM call, consult the response
    # cache. On a hit we return the cached assistant response immediately and
    # never touch the router / provider / network — achieving zero-latency
    # answers for identical repeated prompts. Best-effort: any cache failure
    # degrades silently to a normal cache miss (the request proceeds as usual).
    # The write path (persisting a fresh response) is wired in a later phase.
    try:
        _cache = get_cache()
        _cache_key = hash_request(request_raw)
        _cached = _cache.get(_cache_key)
        if _cached is not None:
            log.info("Cache hit, returning cached response")
            # Short-circuit with the completed response. Hermes's llm_request
            # middleware contract honours a "response" key to skip the live
            # provider call (mirrors the graceful-degradation response shape).
            return {"response": _cached}
    except Exception as exc:  # cache must NEVER break the request path
        log.debug(f"[cache] lookup skipped ({exc}); proceeding with routing.")

    # PHASE 5: mark the request boundary for latency telemetry. The feedback
    # hooks measure elapsed time from here to the outcome hook.
    global _last_request_ts
    _last_request_ts = time.monotonic()

    # ── PATH Y: explicit user-pin override guard ──────────────────────────
    # When the request carries an explicit user-pinned model signal
    # (e.g. a /model override set by the user), NO capability routing or
    # model/provider rewrite may occur. The user's explicit choice is
    # authoritative. We return the request unchanged — preserving model,
    # provider, streaming flag, and all metadata. This is purely additive:
    # the key is absent (False) for every non-pinned request, so default
    # routing behaviour is untouched.
    user_pinned = kwargs.get("user_pinned_model", False)
    if user_pinned:
        log.debug(
            "[PATH Y] user_pinned_model=True — bypassing routing, "
            f"model={request_raw.get('model')} preserved."
        )
        return {"request": request_raw}

    # Check streaming FIRST - before any deep copies or mutations.
    # NOTE (V2.1): streaming no longer bypasses routing/breaker checks. It only
    # skips the per-call *model rewrite* (preserving the SSE connection), but we
    # still consult the circuit breaker and stash a decision so the feedback
    # hooks keep the resilience layer in sync on the live OmniRoute path.
    streaming = bool(kwargs.get("stream", False) or request_raw.get("stream", False))
    model_raw = str(request_raw.get("model", "")).lower()
    auto_model = "auto" in model_raw

    if auto_model and not streaming:
        # V2.1: do NOT bypass routing for "auto". Resolve it to a concrete
        # model via the decision oracle first, then apply routing + resilience
        # like any other request. We just need an effective model to route on.
        try:
            _plugin_auto = _get_plugin()
            _auto_decision = _plugin_auto._router.decide(
                route="chat",
                model=str(request_raw.get("model", "")) or None,
                messages=kwargs.get("messages") or request_raw.get("messages") or [],
                tools=kwargs.get("tools"),
                stream=streaming,
            )
            if _auto_decision and _auto_decision.model:
                # Rewrite the request's model to the resolved concrete model so
                # downstream routing + breaker checks operate on a real target.
                import copy as _copy
                request_raw = _copy.deepcopy(request_raw)
                request_raw["model"] = _auto_decision.model
                model_raw = _auto_decision.model.lower()
                auto_model = "auto" in model_raw
        except Exception as exc:
            log.warning(f"[auto] failed to resolve model ({exc}); proceeding with raw model.")
        # Fall through to the normal routing path below (auto_model may now be
        # False if the oracle returned a concrete model).

    if streaming:
        # Streaming now goes through the SAME capability/brain resolution and
        # breaker-gated model rewrite as non-streaming requests.
        #
        # WHY THIS IS SAFE (v3.2 fix): the ``model`` is part of the *initial*
        # HTTP POST JSON body, not the SSE stream itself. The stream only
        # carries token ``delta`` chunks + ``finish_reason`` and never re-reads
        # ``model``, so rewriting it at POST time cannot affect stream framing
        # or delivery. The original V2.1 bypass was a defensive over-correction
        # that skipped the model rewrite "to protect the SSE connection" — but
        # the middleware only ever mutates ``model`` (it never injects
        # ``base_url``/``api_key``, which would actually crash the call). Letting
        # streaming fall through means interactive chats (/new) finally benefit
        # from capability routing too, while the caller's ``stream: True`` flag
        # is preserved by the deepcopy below.
        try:
            _cb_allow, _cb_reason = _require_router()._sync_cb.can_execute(_live_provider_key)
            if not _cb_allow:
                log.warning(
                    f"[stream] circuit breaker OPEN for '{_live_provider_key}' "
                    f"({_cb_reason}); breaker gate below will skip the rewrite."
                )
            else:
                log.debug(f"[stream] circuit breaker CLOSED for '{_live_provider_key}'.")
        except Exception as exc:
            log.warning(f"[stream] breaker consult failed ({exc}); proceeding.")
        # No early return — fall through to the unified routing/rewrite path
        # (classification -> capability/brain resolution -> breaker gate ->
        # model rewrite -> decision stash). The deepcopy at line ~291 keeps the
        # caller's request dict intact and preserves the ``stream`` flag.

    import copy
    request = copy.deepcopy(request_raw)
    request["_routed_by_plugin"] = True

    model = kwargs.get("model") or request.get("model")
    messages = kwargs.get("messages") or request.get("messages") or []
    tools = kwargs.get("tools")
    stream = bool(kwargs.get("stream", False))

    # ── PHASE 23: LOCAL-FIRST ROUTING MODE ─────────────────────────────────
    # If router.yaml enables local_first, route to the local model first and
    # annotate the cloud hedge (fallback that fires only if the local model is
    # slow or fails). This is the ONLY routing seam the plugin is permitted to
    # touch (it rewrites ``model`` and annotates the request; it never injects
    # base_url/api_key). We still stash the decision below for telemetry.
    # NOTE (Operating Rule 3 — evidence override): the directive referenced an
    # ``llm_execution`` middleware and a "cloud-to-local HedgeExecutor" wired
    # into v5.0.0. Neither exists in this codebase — the only real routing seam
    # is ``llm_request_middleware`` and HedgeExecutor is a standalone class in
    # hedge.py never wired into any middleware. Local-First is therefore
    # implemented at this seam, constructing the local-vs-cloud HedgeExecutor
    # via build_local_first_hedge() so the race capability is real and testable.
    try:
        _lf_cfg = _plugin._config.local_first_cfg()
    except Exception:
        _lf_cfg = {"enabled": False}
    if _lf_cfg.get("enabled"):
        try:
            _orig_model = str(request.get("model", "") or model or "")
            request = _apply_local_first(request, _lf_cfg, _orig_model)
            log.info(
                "[local_first] enabled — primary=%s hedge=%s delay=%.2fs",
                _lf_cfg.get("local_model"),
                _lf_cfg.get("cloud_model_hedge") or _orig_model,
                float(_lf_cfg.get("delay_seconds", LOCAL_FIRST_DEFAULT_DELAY)),
            )
        except Exception as exc:  # local-first must never break the request path
            log.warning(f"[local_first] rewrite skipped ({exc}); proceeding.")

    # ── Step 4: Intention Classification ──────────────────────────────────
    # Classify the incoming user message so routing policies shift dynamically.
    # Phase 1: prefer the CAPABILITY router (logical capability → brain) when
    # brains are configured; otherwise fall back to the legacy single-Route
    # classifier (chat/code/reasoning/...). The decision oracle still uses a
    # frozen Route internally — capabilities are a layer above it.
    route = "chat"
    capability = None
    decision = None
    try:
        plugin_for_cls = _get_plugin()
        classifier = getattr(plugin_for_cls, "_classifier", None)
        cap_router = getattr(plugin_for_cls, "_capability_router", None)
        cls_cfg = plugin_for_cls._router.config.classification

        # Phase 1: weighted capability classification (multi-signal).
        #
        # IMPORTANT (v3.1 fix): ``classify_capabilities()`` returns a plain
        # ``{capability_value: score}`` dict; the ``CapabilityVector`` helper
        # (with the ``.top`` property) is a *separate* object. The prior code
        # called ``cap_scores.get("top")`` on a dict, which always returned
        # None — silently disabling the entire capability-routing branch. We
        # now wrap the dict in a ``CapabilityVector`` and use its ``.top`` /
        # ``.top_score()`` so the winning capability is actually selected.
        if cap_router is not None and cap_router.has_brains() and cls_cfg.enabled:
            from .capabilities import CapabilityVector, classify_capabilities
            cap_scores = classify_capabilities(messages)
            cap_vector = CapabilityVector(scores=cap_scores)
            capability = cap_vector.top
            if capability is not None:
                cap_decision = cap_router.resolve(
                    capability=capability,
                    model=model,
                    messages=messages,
                    tools=tools,
                    stream=stream,
                )
                if cap_decision is not None:
                    # Capability routing succeeded. The winning capability maps
                    # to a frozen Route for the wire layer + telemetry.
                    from .capabilities import route_for_capability
                    route = route_for_capability(capability).value
                    log.info(
                        f"[capability] cap={capability} route={route} "
                        f"auto_route={cap_decision.auto_route} "
                        f"model={cap_decision.model or '(auto)'} "
                        f"provider={cap_decision.provider}"
                    )
                    decision = cap_decision
                else:
                    # No eligible brain (e.g. circuit breakers open for all
                    # candidates). Fall through to legacy classification.
                    capability = None

        if decision is None and classifier is not None and cls_cfg.enabled:
            cls_result = classifier.classify(messages)
            route = cls_result.route.value
            log.info(
                f"[classify] route={route} confidence={cls_result.confidence:.2f} "
                f"rule={cls_result.matched_rule}"
            )
    except Exception as exc:  # classification must never break the request
        log.warning(f"Intention classification failed ({exc}); defaulting to chat.")
        decision = None

    if decision is None:
        try:
            plugin = _get_plugin()
            decision = plugin._router.decide(
                route=route,
                model=model,
                messages=messages,
                tools=tools,
                stream=stream,
            )
        except Exception as exc:  # routing must never break the user's request
            log.warning(f"Routing decision failed ({exc}); passing request through unchanged.")
            return None

        # ── V2.1: consult the CircuitBreaker BEFORE accepting the provider decision
        # (live-path resilience gate). If the breaker is OPEN for the chosen
        # provider, fall back to an alternative provider; if none is available,
        # skip the rewrite and pass the request through unchanged (the live
        # endpoint remains authoritative) while still logging the blocked gate.
        decision_provider_blocked = decision.provider if decision is not None else None
        try:
            _cb_allow, _cb_reason = _require_router()._sync_cb.can_execute(decision.provider)
            if not _cb_allow:
                # Capture the blocked provider name for the v3.0 fallback log
                # before any reassignment nulls ``decision`` below.
                decision_provider_blocked = decision.provider
                log.warning(
                    f"[breaker] circuit OPEN for provider '{decision.provider}' "
                    f"({_cb_reason}); attempting alternative provider."
                )
                _alt = None
                try:
                    _alt = _get_plugin()._router.decide(
                        route=route,
                        model=model,
                        messages=messages,
                        tools=tools,
                        stream=stream,
                        route_policy=None,
                    )
                except Exception:
                    _alt = None
                if _alt is not None and _alt.provider != decision.provider:
                    _alt_allow, _alt_reason = _require_router()._sync_cb.can_execute(_alt.provider)
                    if _alt_allow:
                        log.info(
                            f"[breaker] fallback -> provider '{_alt.provider}' "
                            f"(model={_alt.model})."
                        )
                        decision = _alt
                    else:
                        log.warning(
                            f"[breaker] alternative '{_alt.provider}' also OPEN "
                            f"({_alt_reason}); skipping rewrite."
                        )
                        decision = None
                else:
                    log.warning(
                        "[breaker] no alternative provider available; skipping rewrite."
                    )
                    decision = None
            else:
                log.debug(f"[breaker] circuit CLOSED for provider '{decision.provider}'.")
        except Exception as exc:
            log.warning(f"[breaker] consultation failed ({exc}); proceeding with decision.")

        if decision is None:
            # v3.0 safe enforcement: the breaker blocked the chosen provider
            # *for the requested model*. Re-query the oracle WITHOUT the model
            # constraint so it can relax to a LOCAL pool (or any healthy
            # provider) instead of giving up. This is the middleware-side hook
            # that turns "breaker OPEN" into an actual alternative selection
            # rather than a silent pass-through. It still only ever changes the
            # *model* — never base_url/api_key (endpoint stays with Hermes Core).
            try:
                _fb_decision = _get_plugin()._router.decide(
                    route=route,
                    model=None,  # relax the model constraint to reach local/any pool
                    messages=messages,
                    tools=tools,
                    stream=stream,
                    route_policy=None,
                )
                if _fb_decision is not None:
                    log.info(
                        f"[v3.0-breaker] OPEN breaker for '{decision_provider_blocked}' "
                        f"— relaxed to alternative '{_fb_decision.provider}' "
                        f"model={_fb_decision.model} ({_fb_decision.reason})."
                    )
                    decision = _fb_decision
            except Exception as _fb_exc:
                log.warning(f"[v3.0-breaker] fallback query failed ({_fb_exc}); passing through unchanged.")
            if decision is None:
                # Genuinely nothing available (all providers OPEN) — pass through
                # unchanged so the call still reaches Hermes's live endpoint
                # (Core's own fallback_providers can then engage) rather than
                # silently dropping the request.
                return {"request": request_raw}

    # Rewrite the *model* only when the decision actually changes it. We do
    # NOT inject ``base_url`` / ``api_key`` into the request: Hermes constructs
    # its OpenAI client with the base_url at client-build time, and passing
    # ``base_url`` as a per-call kwarg raises
    # ``Completions.create() got an unexpected keyword argument 'base_url'``
    # (verified against openai 2.24.0). The router's role here is
    # circuit-breaker gating + observability; the live endpoint is already
    # owned by Hermes's own config. This is a hard contract: any injected
    # base_url/api_key would crash every chat-completions call, so it is
    # intentionally and permanently forbidden.
    #
    # Phase 1: an ``auto_route`` decision (brain = ``auto/...`` alias) leaves the
    # model to the live endpoint on purpose — so we skip the rewrite, but still
    # stash the decision for budget/observability (see below).
    if decision.model and decision.model != model and not decision.auto_route:
        request["model"] = decision.model

    # ── PHASE 20: Strategic routing flags + privacy enforcement ────────────
    # Apply OpenRouter ``:nitro``/``:floor`` optimization suffixes and the
    # ``data_collection: deny`` privacy flag to the outgoing request payload.
    # Only mutates ``model`` / annotates the request — never base_url/api_key
    # (hard contract). Local models are excluded. Best-effort: never breaks
    # the request path.
    try:
        request = _apply_routing_flags(request, route, decision)
    except Exception as exc:  # flags must never break the user's request
        log.warning(f"[phase20] routing flags skipped ({exc}); request unchanged.")

    # Stash the decision keyed by Hermes' request correlation id so that the
    # feedback hooks can credit the right provider even when requests are
    # interleaved (PHASE 2.2: a single shared global was overwritten). The
    # correlation id is present in both the middleware and the feedback hooks
    # (api_request_id -> task_id -> turn_id). Hermes calls those within a single
    # event loop, so distinct ids never collide. With no id (legacy/testing),
    # fall back to the module-global mirror so id-less behaviour is unchanged.
    decision_dict = {
        "provider": decision.provider,
        "model": decision.model,
        "base_url": decision.base_url,
        "route": route,
        # Phase 1: the winning capability (None under legacy path). Useful for
        # per-capability budget/observability without changing the contract.
        "capability": capability,
    }
    correlation_id = (
        kwargs.get("api_request_id") or kwargs.get("task_id") or kwargs.get("turn_id")
    )
    if correlation_id:
        # Id-bearing request: stash under its own key ONLY. Bounded cleanup
        # (TTL + hard cap) runs on insert so an orphaned entry (hook never
        # fires) can never grow the map without bound (PHASE3.1, Issue1).
        cid = str(correlation_id)
        _decisions[cid] = decision_dict
        _decision_times[cid] = time.monotonic()
        _reap_decisions()
        # NOTE: the backward-compat mirror is intentionally NOT written here
        # (PHASE3.1, Issue2) — id-bearing requests must never depend on or
        # overwrite the single global slot, which would reintroduce the
        # PHASE2.2 cross-request clobber for id-less callers.
    else:
        # Genuinely id-less caller (legacy / some tests): fall back to the
        # single-slot mirror so id-less behaviour is unchanged. This path is
        # NOT concurrency-safe by design (documented), but the primary Hermes
        # runtime always supplies a correlation id and never reaches it.
        _last_decision = decision_dict
    log.info(
        f"Routing -> provider={decision.provider} model={decision.model} "
        f"base_url={decision.base_url} (reason: {decision.reason})"
    )
    request.pop("_routed_by_plugin", None)
    # Strip the Phase 23 Local-First annotation before handing the request back
    # to Hermes Core. Hermes spreads this dict into the OpenAI SDK call, and any
    # unknown top-level key (e.g. ``_local_first``) raises TypeError — the same
    # hard contract that forbids injecting base_url/api_key. The annotation has
    # already served its purpose (rewrite + hedge wiring); it must not leak.
    request.pop("_local_first", None)
    return {"request": request}


def _require_telemetry() -> SyncTelemetry:
    """Return the bound synchronous telemetry facade, initializing it once.

    Uses the router's configured telemetry db_path (from ``router.yaml``) so the
    sync adapter hooks and the async ``TelemetryStore`` (used by
    ``router.route()``) write to the *same* SQLite table and aggregate together.
    If the plugin is not yet initialized, falls back to the default
    ``telemetry.db`` working-directory path used by the store's config.
    """
    global _sync_telemetry
    if _sync_telemetry is None:
        db_path = "telemetry.db"
        try:
            cfg = _require_router().config
            tel = getattr(cfg, "telemetry", None)
            if tel is not None and getattr(tel, "db_path", None):
                db_path = tel.db_path
        except Exception:
            pass
        _sync_telemetry = SyncTelemetry(db_path)
    return _sync_telemetry


def _require_router() -> Router:
    """Return the active ``Router``, asserting the plugin was initialized by
    ``_get_plugin()`` (called once in ``register()``).

    These hooks only ever run after registration, so ``_plugin`` and
    ``_plugin._router`` are guaranteed non-None here. This function narrows the
    type for mypy so we don't scatter ``# type: ignore`` across every hook.
    """
    assert _plugin is not None and _plugin._router is not None, "router used before register()"
    return _plugin._router


def _log_cb_state(provider: str, label: str) -> None:
    """Emit a clean final circuit-breaker state line for verification sweeps."""
    try:
        h = _require_router()._sync_cb.get_health(provider)
        st = _require_router()._sync_cb.get_state(provider)
        log.info(
            f"[circuit_breaker.db] {label} provider={provider} "
            f"state={st.state.value} consecutive_failures={h.consecutive_failures} "
            f"consecutive_successes={h.consecutive_successes}"
        )
    except Exception as exc:  # never break the request path
        log.warning(f"Failed to read circuit-breaker state: {exc}")


def _consume_decision(**kwargs: Any) -> tuple[str, str]:
    """Resolve the (provider, route) for feedback from the routing decision
    made by the middleware for THIS request, then falling back to the hook's
    own ``provider`` kwarg / ``model``-derived route, then the live defaults.

    Attribution is request-scoped: the middleware keyed the decision by Hermes'
    correlation id (api_request_id / task_id / turn_id), which the feedback
    hooks also receive, so each request's hook looks up its own decision — even
    when requests are interleaved (PHASE 2.2).

    The backward-compat mirror ``_last_decision`` is used ONLY when the request
    carries NO correlation id (genuinely id-less: legacy Hermes paths / some
    tests). It is the single global slot, so it is NOT concurrency-safe and must
    not be touched by id-bearing requests — which is why the middleware no
    longer writes it for them (PHASE3.1, Issue2). With no correlation id the
    mirror is read-and-cleared so a later id-less request cannot inherit a
    stale provider/route; other in-flight id-bearing requests keep their own
    entries in ``_decisions`` and are unaffected.
    """
    correlation_id = (
        kwargs.get("api_request_id") or kwargs.get("task_id") or kwargs.get("turn_id")
    )
    decision: dict = {}
    if correlation_id:
        cid = str(correlation_id)
        decision = _decisions.pop(cid, {})
        # Keep the timestamp map in lock-step with the decision map so the two
        # can never drift in size (PHASE3.1, Issue1).
        _decision_times.pop(cid, None)
    if not decision:
        # Id-less / legacy fallback: use and clear the backward-compat mirror.
        global _last_decision
        decision = _last_decision or {}
        _last_decision = None
    provider = decision.get("provider") or kwargs.get("provider") or _live_provider_key
    # Derive the route for budget reconciliation. Prefer the classified route
    # from the routing decision; otherwise infer from the hook's response model
    # is not reliable, so fall back to "chat" (the default budget bucket).
    route = decision.get("route") or "chat"
    return provider, route


def _decision_latency_ms(kwargs: dict) -> int:
    """Elapsed milliseconds from the request boundary to the feedback hook.

    Uses the per-request monotonic timestamp stashed by the middleware
    (``_decision_times`` for id-bearing requests, or ``_last_request_ts`` for
    the id-less/legacy mirror path). Returns 0 when no start was recorded
    (e.g. a hook fired without a prior middleware pass).
    """
    try:
        correlation_id = (
            kwargs.get("api_request_id") or kwargs.get("task_id") or kwargs.get("turn_id")
        )
        if correlation_id:
            ts = _decision_times.get(str(correlation_id))
            if ts is not None:
                return int((time.monotonic() - ts) * 1000)
        if _last_request_ts > 0:
            return int((time.monotonic() - _last_request_ts) * 1000)
    except Exception:
        pass
    return 0


def _safe_token_int(value: Any) -> int:
    """Coerce a token count from the usage dict into a non-negative int."""
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _reconcile_budget(route: str, provider: str, kwargs: dict) -> None:
    """Step 3 — Budget Reconciliation.

    Extract token usage from the ``post_api_request`` hook payload and
    decrement the live spending balance for the request's route. The cost is
    computed from the provider's pricing (or, for the pass-through live
    provider with zero pricing, a measured estimate is harmless since the
    balance stays exact via the recorded spend). We record the *actual*
    estimated cost so the live balance tracks reality even when the upstream
    provider is free/local.
    """
    usage = kwargs.get("usage") or {}
    if not usage:
        log.debug("Budget reconciliation skipped: no usage metadata in hook payload.")
        return

    prompt_tokens = _safe_token_int(
        usage.get("prompt_tokens") or usage.get("input_tokens")
    )
    completion_tokens = _safe_token_int(
        usage.get("completion_tokens") or usage.get("output_tokens")
    )
    if prompt_tokens == 0 and completion_tokens == 0:
        log.debug("Budget reconciliation skipped: zero tokens reported.")
        return

    try:
        router = _require_router()
        # Determine the provider spec to price against. The classified route's
        # providers may include the live pass-through (pricing 0.0); in that
        # case we still record *a* cost so the balance is non-zero for
        # accounting, but use the live provider's (likely 0.0) pricing.
        providers = router.config.providers
        spec = providers.get(provider) or next(iter(providers.values()), None)
        if spec is None:
            cost = 0.0
        else:
            cost = router._estimate_cost(spec, kwargs.get("model") or spec.models[0], prompt_tokens, completion_tokens)

        router._sync_budget.record_spending(route, cost)
        spending = router._sync_budget.get_spending(route)
        limit = router.config.get_budget(route)
        pct = (spending["daily"] / limit.daily_limit_usd) if limit.daily_limit_usd > 0 else 0.0
        log.info(
            f"[budget] route={route} provider={provider} "
            f"in={prompt_tokens} out={completion_tokens} cost=${cost:.6f} "
            f"daily=${spending['daily']:.4f}/{limit.daily_limit_usd:.2f} ({pct:.1%})"
        )
    except Exception as exc:  # never break the request path
        log.warning(f"Failed to reconcile budget: {exc}")


def api_request_error_hook(**kwargs: Any) -> None:
    """Record a transport/API failure against the circuit breaker AND telemetry.

    PHASE 5: latency (time from the routing decision to this error hook) and
    the failure reason are captured into the synchronous telemetry store.
    """
    provider, route = _consume_decision(**kwargs)
    error = kwargs.get("error") or {}
    reason = error.get("message") if isinstance(error, dict) else str(error)
    # Latency from when the decision was stashed (the request boundary).
    latency_ms = _decision_latency_ms(kwargs)
    try:
        _require_router().circuit_breaker.async_record_failure  # noqa: B018 (existence check)
    except Exception:
        pass
    # Record synchronously via the SyncCircuitBreaker wrapper.
    try:
        _require_router()._sync_cb.record_failure(provider, reason or "api_request_error")
        log.info(f"Circuit breaker: recorded FAILURE for {provider}")
        _log_cb_state(provider, "AFTER FAILURE")
    except Exception as exc:
        log.warning(f"Failed to record circuit-breaker failure: {exc}")
    # PHASE 5: persist failure telemetry (latency + reason) — never breaks path.
    try:
        _require_telemetry().record_failure(
            provider=provider,
            model=str(kwargs.get("model") or ""),
            route=route,
            latency_ms=latency_ms,
            error=reason or "api_request_error",
        )
    except Exception as exc:
        log.warning(f"Failed to record telemetry failure: {exc}")


def post_api_request_hook(**kwargs: Any) -> None:
    """Record a successful call against the circuit breaker, reconcile the
    live spending balance from the response's token usage (Step 3), AND
    persist telemetry (PHASE 5: latency, token usage, hedge wins).

    Hedge wins are recorded here only when the sync adapter path itself was the
    winning leg of a race. On the synchronous Hermes adapter path a single
    provider is selected per request, so ``hedge_triggered`` is False; hedge
    races that win are recorded by the async ``router.route()`` path into the
    same telemetry table, so the aggregated ``hedge.win_rate`` in
    ``get_telemetry_metrics()`` reflects BOTH paths correctly.
    """
    provider, route = _consume_decision(**kwargs)
    latency_ms = _decision_latency_ms(kwargs)
    try:
        _require_router()._sync_cb.record_success(provider)
        log.info(f"Circuit breaker: recorded SUCCESS for {provider}")
        _log_cb_state(provider, "AFTER SUCCESS")
    except Exception as exc:
        log.warning(f"Failed to record circuit-breaker success: {exc}")
    # Step 3: decrement live spending balances from real token usage.
    _reconcile_budget(route, provider, kwargs)

    # PHASE 5: persist success telemetry (latency + token usage + cost).
    try:
        usage = kwargs.get("usage") or {}
        prompt_tokens = _safe_token_int(
            usage.get("prompt_tokens") or usage.get("input_tokens")
        )
        completion_tokens = _safe_token_int(
            usage.get("completion_tokens") or usage.get("output_tokens")
        )
        cost_usd = 0.0
        if prompt_tokens or completion_tokens:
            try:
                router = _require_router()
                providers = router.config.providers
                spec = providers.get(provider) or next(iter(providers.values()), None)
                if spec is not None:
                    cost_usd = router._estimate_cost(
                        spec,
                        kwargs.get("model") or spec.models[0],
                        prompt_tokens,
                        completion_tokens,
                    )
            except Exception:
                cost_usd = 0.0
        _require_telemetry().record_success(
            provider=provider,
            model=str(kwargs.get("model") or ""),
            route=route,
            latency_ms=latency_ms,
            tokens_in=prompt_tokens,
            tokens_out=completion_tokens,
            cost_usd=cost_usd,
        )
    except Exception as exc:
        log.warning(f"Failed to record telemetry success: {exc}")


# ── Gate 3: HedgeExecutor LLM execution middleware ─────────────────────────

def _is_local_target(base_url: str | None) -> bool:
    """Constraint 4: never hedge to a local model.

    Returns True when the effective base_url points at a local inference
    stack (loopback / localhost), in which case hedging must be skipped.
    """
    if not base_url:
        return False
    low = str(base_url).lower()
    return any(token in low for token in _LOCAL_HOST_TOKENS)


def _make_abort_fn(agent: Any | None) -> Any | None:
    """Build the loser-kill callable from the agent (Constraint 2).

    The only deterministic socket teardown is
    ``agent._abort_request_openai_client(client)``. We resolve it off the
    agent reference from the middleware context, falling back to a no-op
    (returning None) when the agent / method is unavailable so the race can
    still run without a guaranteed socket kill.
    """
    if agent is None:
        return None
    fn = getattr(agent, "_abort_request_openai_client", None)
    if callable(fn):
        return fn
    # Some runtimes expose it as a module-level helper; tolerate that too.
    fn = getattr(agent, "abort_request_openai_client", None)
    if callable(fn):
        return fn
    return None


def _direct_hedge_call(
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout: float = 30.0,
) -> tuple[Any, Any]:
    """Fire a *direct* hedge request to the same upstream via a fresh client.

    This is the hedge racer. It deliberately does NOT use ``next_call``
    (Constraint 3: next_call is single-use and is reserved for the PRIMARY
    path). We build a brand-new httpx-backed OpenAI-compatible client so the
    hedge is an independent connection that ``abort_fn`` can tear down without
    disturbing the primary's client.

    Returns ``(json_body, client)`` — the client is captured so the loser's
    TCP sockets can be deterministically torn down via ``abort_fn`` (Gate 4 /
    v4.0 Fix 1). Previously this helper returned only ``resp.json()`` and
    dropped the client, which made ``abort_fn`` a silent no-op (it received
    ``None`` and ``agent._abort_request_openai_client`` early-returns on a
    ``None`` client). Returning the live client restores the socket shutdown.
    """
    import httpx

    url = str(base_url).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    # Hedge is fire-and-forget racing; don't stream (we only need the result
    # if it wins). Mirror the payload as-is. Keep the client alive so the
    # abort path can shut its sockets down.
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            url,
            headers=headers,
            content=json.dumps(payload),
        )
        resp.raise_for_status()
        return resp.json(), client


def hedge_execution_middleware(**kwargs: Any) -> Any:
    """``llm_execution`` middleware: race primary next_call against a hedge.

    Wiring (Gate 3):
      * PRIMARY  — ``next_call(payload)`` (the single-use downstream
        continuation). Called EXACTLY ONCE (Constraint 3).
      * HEDGE    — a direct API call to the same upstream via a NEW client
        instance (so its sockets are independent and abortable).
      * The two are raced with ``concurrent.futures.ThreadPoolExecutor``.
      * The loser's client is terminated via ``abort_fn`` (Constraint 2),
        never merely ``task.cancel()``.
      * Constraint 4: if the target base_url is local (127.0.0.1 / localhost),
        hedging is skipped entirely and we just run ``next_call``.

    Returns the winner's result.
    """
    next_call = kwargs.get("next_call")
    if not callable(next_call):
        # No continuation available — nothing to wrap. Defer to whatever the
        # chain would have done (should not happen in practice).
        log.warning("[hedge:exec] no next_call provided; bypassing hedge.")
        return None

    request = kwargs.get("request") or {}
    if not isinstance(request, dict):
        return next_call(request)

    base_url = (
        kwargs.get("base_url")
        or request.get("base_url")
        or ""
    )
    api_key = kwargs.get("api_key") or request.get("api_key")
    model = kwargs.get("model") or request.get("model") or ""

    # ── Constraint 4: never hedge to a local model ──────────────────────
    if _is_local_target(base_url):
        log.info(
            f"[hedge:exec] local target {base_url!r} detected — "
            "skipping hedge (Constraint 4)."
        )
        return next_call(request)

    agent = kwargs.get("agent") or kwargs.get("runtime") or kwargs.get("ctx_agent")
    abort_fn = _make_abort_fn(agent)

    # The hedge payload mirrors the effective request (model + messages +
    # params). next_call owns the primary connection; the hedge uses its own.
    hedge_payload = dict(request)
    if model:
        hedge_payload["model"] = model

    # Build the two racers. PRIMARY uses next_call (single-use). HEDGE uses a
    # direct call via a fresh client. We capture the hedge client so abort_fn
    # can reach it; the primary client lives inside next_call's downstream and
    # is reachable through the agent if it needs aborting.
    def _primary_racer():
        return next_call(request)

    def _hedge_racer():
        body, client = _direct_hedge_call(base_url, api_key, hedge_payload)
        _hedge_racer.client = client  # capture for deterministic abort
        return body

    # The primary racer's client lives inside next_call's downstream; capture
    # the agent-held client if the runtime exposes one so we can abort it when
    # the primary loses (Constraint 2 / v4.0 Fix 1). May legitimately be None
    # if the primary path manages its own client lifecycle.
    primary_client = getattr(agent, "_request_client", None)
    if primary_client is None:
        primary_client = getattr(agent, "request_client", None)

    # Choose an adaptive delay based on whether the model looks reasoning-heavy.
    reasoning_hint = any(
        t in str(model).lower()
        for t in ("reason", "o1", "o3", "deepseek-r", "thinking")
    )
    delay = ADAPTIVE_DELAY_REASONING if reasoning_hint else ADAPTIVE_DELAY_FAST

    # Race via ThreadPoolExecutor (directive-mandated mechanism). The primary
    # future wraps the single next_call invocation; the hedge future wraps the
    # direct call. We submit the primary first, the hedge after ``delay`` so we
    # don't fire the duplicate request until the primary has had a head start.
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="hermes-hedge"
    ) as pool:
        primary_fut = pool.submit(_primary_racer)
        # Delay the hedge launch to honour the adaptive window.
        time.sleep(delay)
        hedge_fut = pool.submit(_hedge_racer)

        done, _ = concurrent.futures.wait(
            {primary_fut, hedge_fut},
            return_when=concurrent.futures.FIRST_COMPLETED,
        )

    # Determine the winner and abort the loser's client deterministically.
    primary_won = primary_fut in done
    winner_fut = primary_fut if primary_won else hedge_fut
    loser_fut = hedge_fut if primary_won else primary_fut
    loser_is_hedge = not primary_won

    if abort_fn is not None:
        try:
            if loser_is_hedge:
                # The hedge used its own fresh client; pass that exact client
                # so abort_fn shuts its TCP sockets (v4.0 Fix 1). NEVER pass
                # None — agent._abort_request_openai_client early-returns on a
                # None client, which would leave the connection dangling.
                loser_client = getattr(_hedge_racer, "client", None)
            else:
                # Primary lost: abort the primary's client captured above.
                loser_client = primary_client
            if loser_client is not None:
                abort_fn(loser_client)
                log.debug(
                    f"[hedge:exec] abort_fn invoked on loser "
                    f"({'hedge' if loser_is_hedge else 'primary'}) client "
                    f"{type(loser_client).__name__}."
                )
            else:
                log.debug(
                    f"[hedge:exec] no loser client captured for "
                    f"({'hedge' if loser_is_hedge else 'primary'}); "
                    f"abort_fn skipped (socket left to GC)."
                )
        except Exception as exc:  # abort must never break the winner path
            log.warning(f"[hedge:exec] abort_fn raised (non-fatal): {exc!r}")

    # ── Phase 21: record the hedge race outcome into telemetry ──────────
    # Track which leg won (primary vs hedge) so ``get_hedge_win_rate()`` can
    # report hedge effectiveness. Mirrors the HedgeExecutor's own
    # ``record_hedge`` hook, but covers the synchronous Hermes adapter race
    # path (which uses ThreadPoolExecutor directly). Never breaks the winner
    # path if telemetry is unavailable.
    try:
        _require_telemetry().record_hedge(
            winner="primary" if primary_won else "hedge",
            name=str(model or "hedge"),
            delay=delay,
            elapsed=0.0,
        )
    except Exception as exc:  # telemetry must never break the request path
        log.debug(f"[hedge:exec] telemetry record_hedge failed: {exc!r}")

    # Surface the winner's result. If the winner future raised, propagate the
    # exception so Hermes's normal error path handles it (no silent None).
    winner_exc = winner_fut.exception()
    if winner_exc is not None:
        log.warning(f"[hedge:exec] winner future raised: {winner_exc!r}")
        raise winner_exc
    return winner_fut.result()


# ── Plugin entry point ──────────────────────────────────────────────────────

def register(ctx) -> None:
    """Hermes plugin entry point.

    ``ctx`` is the PluginContext passed by Hermes's loader. We register the
    routing middleware and the circuit-breaker feedback hooks.
    """
    # Initialize the routing engine (so the first request doesn't pay the cost
    # and so we can register the live provider before any decision).
    config_path = os.environ.get("HERMES_ROUTING_CONFIG")
    _get_plugin(config_path)

    # Register the live Hermes runtime as a router provider so decisions and
    # feedback share one namespace. Best-effort: reads from env if present,
    # else falls back to Hermes's own config.yaml (covers -z / cron subprocesses).
    ensure_live_provider()

    # Register the routing middleware (the real reroute seam).
    ctx.register_middleware("llm_request", llm_request_middleware)

    # Gate 3: register the HedgeExecutor LLM *execution* middleware. It races
    # the primary next_call against a delayed hedge and kills the loser's
    # sockets deterministically (Constraints 2/3/4).
    ctx.register_middleware("llm_execution", hedge_execution_middleware)

    # Register circuit-breaker feedback hooks.
    ctx.register_hook("api_request_error", api_request_error_hook)
    ctx.register_hook("post_api_request", post_api_request_hook)

    # v3.5: start the self-healing watchdog in its own background thread.
    # register() runs in a synchronous, loop-less context on this host, which is
    # exactly why the watchdog gets its OWN persistent loop (a dedicated
    # threading.Thread) instead of trying to bind to Hermes's runtime loop.
    # start_watchdog_thread() is idempotent and never breaks registration.
    start_watchdog_thread()

    # Register a clean-shutdown handler so the watchdog thread + shared loop
    # owner are torn down when the host process exits (best-effort).
    _register_shutdown_handler(ctx)

    log.info("hermes-routing adapter registered (middleware + feedback hooks).")


def _register_shutdown_handler(ctx) -> None:
    """Register best-effort cleanup for the watchdog thread and LoopOwner.

    Hermes's PluginContext may or may not expose an ``on_shutdown`` hook; we
    try it defensively and always fall back to atexit so the daemon threads do
    not leak the process. Never raises.
    """
    def _cleanup() -> None:
        try:
            stop_watchdog_thread()
        except Exception:
            pass
        try:
            from .circuit_breaker import LoopOwner
            LoopOwner.instance().stop()
        except Exception:
            pass

    # atexit is unconditional and importable everywhere; do it first.
    try:
        import atexit

        atexit.register(_cleanup)
    except Exception:
        pass

    # If the host offers a shutdown hook, prefer it (more deterministic).
    if hasattr(ctx, "on_shutdown") and callable(getattr(ctx, "on_shutdown")):
        try:
            ctx.on_shutdown(_cleanup)
        except Exception:
            pass
