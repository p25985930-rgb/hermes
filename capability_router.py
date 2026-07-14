"""
hermes_routing/capability_router.py — Phase 1 capability → Decision resolver.

This is a THIN wrapper over the existing ``Router.decide()`` synchronous oracle.
It does not re-implement provider scoring, circuit-breaker gating, or budget
logic — it only translates a winning capability into the inputs ``decide()``
already understands (a frozen Route + an optional model/route-policy override),
then delegates. This is what keeps ``contract.py`` and the decision core frozen.

Owned by the plugin instance (``plugin._capability_router``), not a module
global, so there is no new process-wide routing singleton.

Excluded from Phase 1 (per scope): adaptive learning, chaining, model-health.
"""
from __future__ import annotations

import logging
from typing import Any

from .capabilities import (
    build_policy_for_brain,
    parse_brain_token,
    route_for_capability,
)
from .contract import Route
from .models import BrainConfig, Decision

log = logging.getLogger("hermes.routing.capability_router")

# The live provider key registered by the adapter (adapter._live_provider_key).
# Used so auto-brain decisions attribute feedback correctly even though the
# concrete model is left to the live endpoint.
_LIVE_PROVIDER_KEY = "hermes"


class CapabilityRouter:
    """Resolves a capability to a routing Decision using configured brains."""

    def __init__(self, brains: dict[str, BrainConfig], router: Any, live_provider_key: str = _LIVE_PROVIDER_KEY):
        # brains keyed by capability value (lowercase string)
        self.brains = brains or {}
        self._router = router
        self._live_provider_key = live_provider_key

    def has_brains(self) -> bool:
        return bool(self.brains)

    def resolve(
        self,
        capability: str,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> Decision | None:
        """Return a Decision for the winning capability, or None to fall back.

        None is returned when:
          * the capability has no configured brain, or
          * every candidate token (primary + fallbacks) fails to resolve to an
            eligible provider (circuit breaker open, no matching provider, ...).

        In both cases the caller should fall back to the legacy
        classify → route → decide() path, so behavior is unchanged for users who
        have not declared brains.
        """
        brain = self.brains.get(capability)
        if brain is None:
            return None

        route = route_for_capability(capability)
        candidates = [brain.primary, *list(brain.fallbacks)]

        last_err: Exception | None = None
        for token in candidates:
            if not token:
                continue
            is_auto, concrete_model = parse_brain_token(token)

            # Auto brains leave the model to the live endpoint (OmniRoute). We
            # still return a Decision so the adapter can stash the capability
            # for budget/observability, but with no model rewrite.
            if is_auto:
                return Decision(
                    provider=self._live_provider_key,
                    model=None,  # type: ignore[arg-type]
                    base_url="",
                    api_key_env="",
                    reason=f"auto brain '{token}' (model left to live endpoint)",
                    score=0.0,
                    auto_route=True,
                )

            policy_override = build_policy_for_brain(capability, brain, route)
            try:
                decision = self._router.decide(
                    route=route,
                    model=concrete_model,
                    messages=messages,
                    tools=tools,
                    stream=stream,
                    route_policy=policy_override,
                )
            except ValueError as exc:
                # No eligible provider for this candidate; try the next fallback.
                last_err = exc
                log.debug(f"Capability '{capability}' token '{token}' failed: {exc}")
                continue
            if decision is None:
                continue
            return decision

        log.debug(f"Capability '{capability}' resolved no eligible brain; falling back. last_err={last_err}")
        return None
