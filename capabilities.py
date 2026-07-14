"""
hermes_routing/capabilities.py — Phase 1 Capability Layer.

Logical capabilities are the *stable API* the router exposes to users. Model
names are implementation details that live only in configuration. A capability
(e.g. ``coding``) maps to an existing frozen :class:`~hermes_routing.contract.Route`
plus an optional policy override, and resolves to a ``brain`` (a primary model
token + fallbacks) declared in ``router.yaml``.

This module is INTERNAL. It does not live in ``contract.py`` (which is frozen).
Capabilities sit *above* the frozen ``Route`` enum: multiple capabilities may
collapse to the same Route (e.g. ``creative`` and ``fast`` both map to CHAT),
but the router still speaks ``Route`` on its wire.

The weighted classifier returns a full capability vector (every matched
capability scored), so the caller picks the highest-scoring capability. This is
deliberately NOT ML — pure deterministic regex scoring with per-rule weights.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .contract import Policy, ProviderTier, Route
from .models import BrainConfig, RoutePolicyInternal

log = logging.getLogger("hermes.routing.capabilities")


class Capability(str, Enum):
    """Logical capability vocabulary (internal, not part of the frozen contract)."""

    CONVERSATION = "conversation"
    CODING = "coding"
    REASONING = "reasoning"
    VISION = "vision"
    TOOL_USE = "tool_use"
    CREATIVE = "creative"
    SUMMARISATION = "summarisation"
    TRANSLATION = "translation"
    ANALYSIS = "analysis"
    LOCAL_PRIVATE = "local_private"
    FAST = "fast"
    CHEAP = "cheap"


# Every capability resolves to exactly one frozen Route for the wire layer.
CAPABILITY_TO_ROUTE: dict[str, Route] = {
    Capability.CONVERSATION.value: Route.CHAT,
    Capability.CODING.value: Route.CODE,
    Capability.REASONING.value: Route.REASONING,
    Capability.VISION.value: Route.VISION,
    Capability.TOOL_USE.value: Route.TOOL_USE,
    Capability.CREATIVE.value: Route.CHAT,
    Capability.SUMMARISATION.value: Route.CHAT,
    Capability.TRANSLATION.value: Route.CHAT,
    Capability.ANALYSIS.value: Route.REASONING,
    Capability.LOCAL_PRIVATE.value: Route.LOCAL,
    Capability.FAST.value: Route.CHAT,
    Capability.CHEAP.value: Route.CHAT,
}

# Default policy applied when a capability's brain does not specify one.
CAPABILITY_DEFAULT_POLICY: dict[str, Policy] = {
    Capability.CODING.value: Policy.BEST_QUALITY,
    Capability.REASONING.value: Policy.BEST_QUALITY,
    Capability.VISION.value: Policy.BEST_QUALITY,
    Capability.ANALYSIS.value: Policy.BEST_QUALITY,
    Capability.LOCAL_PRIVATE.value: Policy.LOCAL_FIRST,
    Capability.FAST.value: Policy.FASTEST,
    Capability.CHEAP.value: Policy.CHEAPEST,
    # The rest fall through to whatever the route's configured policy is.
}


@dataclass
class CapabilityVector:
    """Full weighted scoring across all capabilities for one request."""

    scores: dict[str, float] = field(default_factory=dict)

    @property
    def top(self) -> str | None:
        if not self.scores:
            return None
        return max(self.scores, key=self.scores.get)

    def top_score(self) -> float:
        if not self.scores:
            return 0.0
        return self.scores[self.top]  # type: ignore[return-value]


# Capability scoring rules: (pattern, capability_value, weight).
# A request may match several rules across different capabilities; we keep the
# MAX weight per capability so a strong signal dominates (e.g. a fenced code
# block scores coding at 0.95 even if the text also mentions "analyze").
_CAPABILITY_RULES: list[tuple[re.Pattern[str], str, float]] = [
    (re.compile(r"\b(write|create|implement|debug|fix|refactor|optimize|review)\b.*\b(code|function|class|script|program|algorithm)\b", re.IGNORECASE), Capability.CODING.value, 0.94),
    (re.compile(r"\b(python|javascript|typescript|rust|go|java|c\+\+|sql|html|css|react|vue|django|flask|fastapi|api|kubernetes|docker|github|git)\b", re.IGNORECASE), Capability.CODING.value, 0.88),
    (re.compile(r"```"), Capability.CODING.value, 0.95),
    (re.compile(r"\b(step by step|think|reason|analyze|analyse|explain why|prove|derive|logic|deduce)\b", re.IGNORECASE), Capability.REASONING.value, 0.90),
    (re.compile(r"\b(compare|contrast|evaluate|assess|critique|trade.?off|why|how does|what if|suppose|hypothesize)\b", re.IGNORECASE), Capability.REASONING.value, 0.80),
    (re.compile(r"\b(image|picture|photo|screenshot|diagram|chart|graph|visual|ocr|read.*image)\b", re.IGNORECASE), Capability.VISION.value, 0.92),
    (re.compile(r"\b(search|lookup|find|browse|fetch|query|function call|tool|current|latest|recent|today|weather|stock|news)\b", re.IGNORECASE), Capability.TOOL_USE.value, 0.85),
    (re.compile(r"\b(write a story|poem|song|brainstorm|creative|imagine|tagline|marketing copy)\b", re.IGNORECASE), Capability.CREATIVE.value, 0.88),
    (re.compile(r"\b(summariz|summary|tl;dr|condense|recap|bullet points)\b", re.IGNORECASE), Capability.SUMMARISATION.value, 0.90),
    (re.compile(r"\b(translat|in french|in spanish|in german|to (chinese|japanese|korean))\b", re.IGNORECASE), Capability.TRANSLATION.value, 0.90),
    (re.compile(r"\b(analysis|report|insights|trends|metrics|dashboard|data)\b", re.IGNORECASE), Capability.ANALYSIS.value, 0.85),
    (re.compile(r"\b(local|offline|private|no internet|on-device|ollama|confidential)\b", re.IGNORECASE), Capability.LOCAL_PRIVATE.value, 0.90),
    (re.compile(r"\b(quick|fast|asap|brief|short answer|just (tell|give))\b", re.IGNORECASE), Capability.FAST.value, 0.82),
    (re.compile(r"\b(cheap|free|low cost|minimal|small model|tiny)\b", re.IGNORECASE), Capability.CHEAP.value, 0.82),
    (re.compile(r"\b(hello|hi|hey|chat|talk|conversation|how are you)\b", re.IGNORECASE), Capability.CONVERSATION.value, 0.82),
    (re.compile(r"\b(what|when|where|who)\b", re.IGNORECASE), Capability.CONVERSATION.value, 0.55),
]


def classify_capabilities(messages: list[dict[str, Any]]) -> dict[str, float]:
    """Return a capability vector: ``{capability_value: score}`` for matched caps.

    Deterministic, O(rules). Only capabilities with at least one matching rule
    are present in the returned dict, so an empty dict means "no signal" and the
    caller should fall back to legacy single-route classification.
    """
    text = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            text = msg.get("content", "") or ""
            break
    if not text:
        last = messages[-1] if messages else {}
        text = last.get("content", "") if isinstance(last, dict) else ""

    scores: dict[str, float] = {}
    for pattern, capability, weight in _CAPABILITY_RULES:
        if pattern.search(text):
            scores[capability] = max(scores.get(capability, 0.0), weight)
    return scores


def route_for_capability(capability: str) -> Route:
    """Map a capability value to its frozen Route (defaults to CHAT)."""
    return CAPABILITY_TO_ROUTE.get(capability, Route.CHAT)


def policy_for_capability(capability: str, brain: BrainConfig | None = None) -> Policy | None:
    """Resolve the policy to apply for a capability.

    Explicit brain ``policy`` wins; otherwise the capability default; otherwise
    None (meaning: use the route's configured policy).
    """
    if brain and brain.policy:
        try:
            return Policy(brain.policy)
        except ValueError:
            log.warning(f"Invalid policy '{brain.policy}' in brain for '{capability}'; ignoring.")
    return CAPABILITY_DEFAULT_POLICY.get(capability)


def parse_brain_token(token: str) -> tuple[bool, str | None]:
    """Parse a brain primary/fallback token.

    Returns ``(is_auto, concrete_model)``:
      * ``auto/best-coding``  -> ``(True, None)``  (leave model to live endpoint)
      * ``opencode-zen/hy3-free`` / ``ollama/qwen3`` -> ``(False, token)``
    """
    if not token:
        return (False, None)
    if token.startswith("auto/") or "/" not in token:
        # "auto/..." aliases are resolved by the live endpoint (OmniRoute); any
        # bare token without a provider prefix is also treated as auto/opaque.
        return (True, None)
    return (False, token)


def build_policy_for_brain(capability: str, brain: BrainConfig, route: Route) -> RoutePolicyInternal | None:
    """Construct a RoutePolicyInternal override for a brain, if warranted.

    Only builds an override when the brain forces a policy or disallows cloud.
    Returns None when the route's configured policy should be used as-is.
    """
    policy = policy_for_capability(capability, brain)
    tiers = None
    if brain.allow_cloud is False:
        tiers = (ProviderTier.LOCAL,)
    if policy is None and tiers is None:
        return None
    return RoutePolicyInternal(
        route=route,
        policy=policy if policy is not None else Policy.BALANCED,
        preferred_tiers=tiers if tiers is not None else (ProviderTier.FREE, ProviderTier.PAID, ProviderTier.LOCAL),
    )
