"""
hermes_routing/config.py — router.yaml loader with hot-reload + env expansion.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

import yaml

from .contract import Policy, ProviderTier, Route
from .models import (
    BudgetConfig,
    CircuitBreakerConfig,
    ClassificationConfig,
    HedgingConfig,
    LocalProviderConfig,
    ProviderPolicyConfig,
    ProviderSpec,
    RoutePolicyInternal,
    RouterConfig,
    TelemetryConfig,
    BrainConfig,
)

log = logging.getLogger("hermes.routing.config")


def _resolve_default_path() -> Path:
    """Resolve the default router.yaml location robustly.

    Primary resolution is the flat layout: the file sitting next to this
    module (``<pkg>/router.yaml``) when running from source. That also matches
    the installed-wheel case where only ``router.yaml.example`` ships as
    package data (the loader then falls back to the example — see
    ``RouteConfig._load``).

    If the package is imported from a *non-flat* layout (e.g. a nested
    namespace, a bundled submodule, or a frozen/one-file build where ``__file__``
    does not sit directly above ``router.yaml``), we walk **up** the directory
    tree from this module to the filesystem root and pick the nearest ancestor
    that actually contains ``router.yaml`` (preferred) or ``router.yaml.example``
    (fallback). This guarantees ``DEFAULT_PATH`` always points at a real config
    file when one exists anywhere in the import path, instead of silently
    resolving to a path whose parent is unrelated to the data file.
    """
    here = Path(__file__).resolve().parent
    # 1) Flat layout: data file next to this module.
    flat = here / "router.yaml"
    if flat.exists():
        return flat
    flat_example = here / "router.yaml.example"
    if flat_example.exists():
        return flat_example
    # 2) Non-flat layout: search upward for the nearest enclosing config.
    for candidate_dir in [here, *here.parents]:
        direct = candidate_dir / "router.yaml"
        if direct.exists():
            return direct
    for candidate_dir in [here, *here.parents]:
        example = candidate_dir / "router.yaml.example"
        if example.exists():
            return example
    # 3) Nothing found: keep the flat default so the loader can emit its
    #    graceful empty-config warning rather than a raw FileNotFoundError.
    return flat


DEFAULT_PATH = _resolve_default_path()
EXAMPLE_PATH = Path(__file__).parent / "router.yaml.example"
_ENV_RE = re.compile(r"\$\{([^}]+)\}")


def _expand(v: Any) -> Any:
    """Recursively expand ${ENV_VAR} in strings."""
    if isinstance(v, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), v)
    if isinstance(v, dict):
        return {k: _expand(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_expand(i) for i in v]
    return v


class RouteConfig:
    """Thread-safe router.yaml loader with hot-reload support."""

    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = path
        self._raw: dict = {}
        self._mtime: float = 0.0
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        with self._lock:
            # If the requested path is missing, gracefully fall back rather than
            # throwing a raw FileNotFoundError. This matters in production: when the
            # package is installed as a wheel, __file__-relative router.yaml does not
            # exist (only router.yaml.example is shipped as package data), so a bare
            # get_config() call would otherwise crash on first use.
            source = self.path
            if not source.exists() and self.path == DEFAULT_PATH and EXAMPLE_PATH.exists():
                source = EXAMPLE_PATH
                log.info(f"router.yaml not found at {self.path}; falling back to {EXAMPLE_PATH}")

            if not source.exists():
                # Neither the configured file nor the example exists. Initialize an
                # empty config so the router can still be constructed (callers must
                # supply providers/policies explicitly, or the global will be inert).
                self._raw = {}
                self._mtime = 0.0
                log.warning(
                    f"No router config found at {self.path} (and no {EXAMPLE_PATH}). "
                    f"Initializing an empty RouterConfig."
                )
                return

            mtime = source.stat().st_mtime
            if mtime != self._mtime or self._raw == {}:
                try:
                    with Path(source).open() as f:
                        self._raw = _expand(yaml.safe_load(f) or {})
                except yaml.YAMLError:
                    # Corrupt config must not silently produce an empty/working config.
                    raise
                self._mtime = mtime
                log.info(f"router config loaded ({source})")

    def _c(self) -> dict:
        self._load()
        return self._raw

    def replace_raw(self, section: str, key: str, value: Any) -> None:
        """Test/utility hook: patch a value in a top-level config section in memory.

        Operates on the already-loaded raw dict (after env expansion). Used by the
        test suite to redirect DB paths without touching the config file on disk.
        """
        with self._lock:
            self._c().setdefault(section, {})[key] = value

    def reload(self) -> None:
        """Force reload from disk."""
        with self._lock:
            self._mtime = 0.0
            self._load()

    # ── Accessors ─────────────────────────────────────────────────────────────

    def openrouter_key(self) -> str:
        return str(self._c().get("openrouter_key", os.environ.get("OPENROUTER_API_KEY", "")))

    def route(self, name: str) -> dict:
        routes = self._c().get("routes", {})
        return dict(routes.get(name, routes.get("chat", {})))

    def route_names(self) -> list[str]:
        return list(self._c().get("routes", {}).keys())

    def provider_policy(self) -> ProviderPolicyConfig:
        pp = self._c().get("provider_policy", {})
        return ProviderPolicyConfig(
            data_collection=pp.get("data_collection", "deny"),
            allow_fallbacks=pp.get("allow_fallbacks", True),
            sort_default=pp.get("sort_default", "throughput"),
        )

    # ── PHASE 20: Strategic routing flags + privacy enforcement ──────────────
    # OpenRouter-specific model optimization suffixes (`:nitro` = lowest
    # latency, `:floor` = cheapest) and the privacy flag that must ride along
    # on every OpenRouter-bound request.
    #
    # The adapter middleware owns the *only* seam it is allowed to touch: the
    # outgoing ``request`` dict it returns to Hermes Core (it may rewrite
    # ``model`` and annotate the request, but never ``base_url``/``api_key`` or
    # the OpenAI client itself — that is Hermes Core's domain). So these flags
    # are expressed as (a) model-string suffixes and (b) a ``data_collection``
    # annotation on the request payload, both gated to OpenRouter targets.
    def model_optimization(self) -> dict:
        """Return the model-optimization configuration block.

        Keys (all optional, with sane defaults):
          nitro_suffix   -> str  (default ":nitro")
          floor_suffix   -> str  (default ":floor")
          # Route -> "nitro" | "floor" | "" (no suffix). Empty string means
          # "do not add a suffix for this route" (e.g. local-only routes).
          route_optimization -> dict[str, str]
          # Base-url tokens that identify an OpenRouter (cloud, billable)
          # target. Suffixes/privacy flags apply ONLY to these.
          openrouter_base_url_tokens -> list[str]
          # Base-url tokens that identify a LOCAL target. Suffixes are NEVER
          # applied to local models (Constraint: local = no cloud optimization).
          local_base_url_tokens -> list[str]
          # When True (default), also treat any model slug containing a "/"
          # (OpenRouter owner/model form, e.g. "opencode-zen/hy3-free") as an
          # OpenRouter target even if base_url is not resolvable.
          treat_slash_model_as_openrouter -> bool
          enabled -> bool  (master switch; default True)
        """
        mo = self._c().get("model_optimization", {})
        default_route_opt = {
            "chat": "nitro",
            "conversation": "nitro",
            "code": "nitro",
            "reasoning": "floor",
            "vision": "nitro",
            "tool_use": "nitro",
            "embedding": "floor",
            "local": "",
            "default": "nitro",
        }
        route_opt = {**default_route_opt, **(mo.get("route_optimization", {}) or {})}
        return {
            "enabled": mo.get("enabled", True),
            "nitro_suffix": mo.get("nitro_suffix", ":nitro"),
            "floor_suffix": mo.get("floor_suffix", ":floor"),
            "route_optimization": route_opt,
            "openrouter_base_url_tokens": mo.get(
                "openrouter_base_url_tokens", ["openrouter.ai", "openrouter.com"]
            ),
            "local_base_url_tokens": mo.get(
                "local_base_url_tokens",
                ["127.0.0.1", "localhost", "0.0.0.0", "::1"],
            ),
            "treat_slash_model_as_openrouter": mo.get(
                "treat_slash_model_as_openrouter", True
            ),
        }

    def hedge_rule(self, route: str) -> dict | None:
        rules = self._c().get("hedging", {}).get("rules", {})
        r = rules.get(route, {})
        return None if (not r or r.get("threshold_ms") == "disabled") else r

    def circuit_cfg(self) -> CircuitBreakerConfig:
        cb = self._c().get("circuit_breaker", {})
        return CircuitBreakerConfig(
            failure_threshold=cb.get("failure_threshold", 5),
            success_threshold=cb.get("success_threshold", 2),
            timeout_seconds=cb.get("timeout_seconds", 30.0),
            half_open_max_calls=cb.get("half_open_max_calls", 3),
        )

    def telemetry_cfg(self) -> TelemetryConfig:
        tel = self._c().get("telemetry", {})
        return TelemetryConfig(
            enabled=tel.get("enabled", True),
            db_path=tel.get("db_path", "telemetry.db"),
            retention_days=tel.get("retention_days", 30),
            batch_size=tel.get("batch_size", 100),
            flush_interval_seconds=tel.get("flush_interval_seconds", 5.0),
        )

    def local_cfg(self) -> LocalProviderConfig:
        loc = self._c().get("local", {})
        return LocalProviderConfig(
            enabled=loc.get("enabled", True),
            base_url=loc.get("base_url", "http://localhost:11434/v1"),
            api_key_env=loc.get("api_key_env", "OLLAMA_API_KEY"),
            default_model=loc.get("default_model", "llama3.2"),
            models=loc.get("models", ["llama3.2", "llama3.1", "mistral", "codellama"]),
        )

    # ── PHASE 23: Local-First routing mode ──────────────────────────────────
    def local_first_cfg(self) -> dict:
        """Return the ``local_first`` config block (Phase 23, v5.1.0).

        Keys:
          enabled          -> bool  (master switch; default False)
          local_model      -> str   (local model ID to route to first)
          cloud_model_hedge-> str   (cloud model used as the fallback hedge;
                                     empty string = use the originally-requested
                                     model)
          delay_seconds    -> float (short adaptive window before the cloud
                                     hedge launches; default 0.5)
        """
        lf = self._c().get("local_first", {}) or {}
        return {
            "enabled": bool(lf.get("enabled", False)),
            "local_model": str(lf.get("local_model", "")),
            "cloud_model_hedge": str(lf.get("cloud_model_hedge", "")),
            "delay_seconds": float(lf.get("delay_seconds", 0.5)),
        }

    def policy_cfg(self) -> dict[str, Policy]:
        policies = self._c().get("policies", {})
        return {k: Policy(v) for k, v in policies.items()}

    def budget_cfg(self, route: str) -> BudgetConfig:
        b = self._c().get("budgets", {})
        rc = b.get(route, b.get("default", {}))
        return BudgetConfig(
            daily_limit_usd=rc.get("daily_limit_usd", 10.0),
            monthly_limit_usd=rc.get("monthly_limit_usd", 100.0),
            alert_threshold_pct=rc.get("alert_threshold_pct", 0.8),
        )

    def classification_cfg(self) -> ClassificationConfig:
        cls = self._c().get("classification", {})
        return ClassificationConfig(
            enabled=cls.get("enabled", True),
            model=cls.get("model", "local"),
            threshold=cls.get("threshold", 0.7),
            fallback_route=Route(cls.get("fallback_route", "chat")),
        )

    def brains_cfg(self) -> dict[str, BrainConfig]:
        """Phase 1 — logical capability brains (optional config section).

        Absent ``brains:`` yields an empty dict, so the capability router behaves
        as a pass-through (legacy route-based routing is used unchanged).
        """
        raw_brains = self._c().get("brains", {}) or {}
        out: dict[str, BrainConfig] = {}
        for cap, cfg in raw_brains.items():
            if not isinstance(cfg, dict):
                continue
            out[str(cap)] = BrainConfig(
                capability=str(cap),
                primary=cfg.get("primary"),
                fallbacks=tuple(cfg.get("fallbacks", []) or []),
                policy=cfg.get("policy"),
                allow_cloud=cfg.get("allow_cloud"),
            )
        return out

    def chains_cfg(self) -> dict[str, list[str]]:
        """Phase 1 — chained-brain definitions (schema only; execution deferred).

        This accessor is provided so the config loader is forward-compatible with
        the (out-of-scope-for-this-PR) chaining feature. It is never read by the
        Phase 1 code path.
        """
        raw = self._c().get("chains", {}) or {}
        return {str(k): list(v) for k, v in raw.items() if isinstance(v, (list, tuple))}

    def providers_cfg(self) -> dict[str, dict]:
        return dict(self._c().get("providers", {}))

    def openrouter_models_cfg(self) -> dict:
        return dict(self._c().get("openrouter_models", {}))

    def build_router_config(self) -> RouterConfig:
        """Build complete RouterConfig from loaded YAML."""
        raw = self._c()

        # Build provider specs
        providers = {}
        providers_cfg = raw.get("providers", {})
        openrouter_models = raw.get("openrouter_models", {})

        # Add configured providers
        for name, cfg in providers_cfg.items():
            providers[name] = ProviderSpec(
                name=name,
                tier=ProviderTier(cfg.get("tier", "paid")),
                base_url=cfg.get("base_url", ""),
                api_key_env=cfg.get("api_key_env", ""),
                models=tuple(cfg.get("models", [])),
                supports_streaming=cfg.get("supports_streaming", True),
                supports_tools=cfg.get("supports_tools", True),
                supports_vision=cfg.get("supports_vision", False),
                max_context=cfg.get("max_context", 4096),
                pricing_per_1k_in=cfg.get("pricing_per_1k_in", 0.0),
                pricing_per_1k_out=cfg.get("pricing_per_1k_out", 0.0),
                rpm_limit=cfg.get("rpm_limit", 60),
                tpm_limit=cfg.get("tpm_limit", 100_000),
                headers=cfg.get("headers", {}),
                extra=cfg.get("extra", {}),
            )

        # Add OpenRouter models as virtual provider — but never clobber a
        # user-configured "openrouter" entry (which may carry real pricing).
        if openrouter_models and "openrouter" not in providers:
            providers["openrouter"] = ProviderSpec(
                name="openrouter",
                tier=ProviderTier.PAID,
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
                models=tuple(openrouter_models.keys()),
                supports_streaming=True,
                supports_tools=True,
                supports_vision=True,
                max_context=128000,
                pricing_per_1k_in=0.0,
                pricing_per_1k_out=0.0,
                rpm_limit=100,
                tpm_limit=200_000,
            )

        # Add local provider — but only if the user hasn't already defined a
        # "local" provider in their config. The user's entry (which may carry
        # real pricing for a local gateway/proxy) must win; we must not
        # overwrite it with the zero-priced default above.
        local_cfg = self.local_cfg()
        if local_cfg.enabled and "local" not in providers:
            providers["local"] = ProviderSpec(
                name="local",
                tier=ProviderTier.LOCAL,
                base_url=local_cfg.base_url,
                api_key_env=local_cfg.api_key_env,
                models=tuple(local_cfg.models),
                supports_streaming=True,
                supports_tools=True,
                supports_vision=False,
                max_context=8192,
                pricing_per_1k_in=0.0,
                pricing_per_1k_out=0.0,
                rpm_limit=1000,
                tpm_limit=1_000_000,
            )

        # Build route policies
        routes = {}
        routes_cfg = raw.get("routes", {})
        for name, rcfg in routes_cfg.items():
            try:
                route_enum = Route(name)
            except ValueError:
                route_enum = Route.CHAT

            policy_name = rcfg.get("policy", "balanced")
            try:
                policy = Policy(policy_name)
            except ValueError:
                policy = Policy.BALANCED

            hedge_cfg = self.hedge_rule(name)
            hedge_enabled = hedge_cfg is not None
            hedge_threshold = hedge_cfg.get("threshold_ms", 5000) if hedge_cfg else 5000

            routes[name] = RoutePolicyInternal(
                route=route_enum,
                policy=policy,
                max_latency_ms=rcfg.get("max_latency_ms"),
                max_cost_per_1k=rcfg.get("max_cost_per_1k"),
                min_quality=rcfg.get("min_quality"),
                allow_fallback=rcfg.get("allow_fallback", True),
                preferred_tiers=tuple(
                    ProviderTier(t) for t in rcfg.get("preferred_tiers", ["free", "paid", "local"])
                ),
                hedge=hedge_enabled,
                hedge_threshold_ms=hedge_threshold,
            )

        # Ensure default route exists
        if "chat" not in routes:
            routes["chat"] = RoutePolicyInternal(route=Route.CHAT, policy=Policy.BALANCED)

        # Budgets
        budgets = {}
        for route_name in routes.keys():
            budgets[route_name] = self.budget_cfg(route_name)
        if "default" not in budgets:
            budgets["default"] = BudgetConfig()

        return RouterConfig(
            openrouter_key=self.openrouter_key(),
            routes=routes,
            provider_policy=self.provider_policy(),
            circuit_breaker=self.circuit_cfg(),
            hedging=HedgingConfig(
                enabled=raw.get("hedging", {}).get("enabled", False),
                threshold_ms=raw.get("hedging", {}).get("default_threshold_ms", 5000),
                max_hedge_attempts=raw.get("hedging", {}).get("max_hedge_attempts", 1),
            ),
            telemetry=self.telemetry_cfg(),
            local=local_cfg,
            budgets=budgets,
            classification=self.classification_cfg(),
            providers=providers,
            policies=self.policy_cfg(),
            route_names=list(routes.keys()),
            brains=self.brains_cfg(),
            chains=self.chains_cfg(),
        )


# Global config instance
_config: RouteConfig | None = None
_config_lock = threading.Lock()


def get_config(path: Path | None = None) -> RouteConfig:
    """Get or create global config instance."""
    global _config
    with _config_lock:
        if _config is None or path is not None:
            _config = RouteConfig(path or DEFAULT_PATH)
        assert _config is not None
        return _config


def reload_config() -> RouteConfig:
    """Force reload global config."""
    global _config
    with _config_lock:
        if _config is not None:
            _config.reload()
        assert _config is not None
        return _config
