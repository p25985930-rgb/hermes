"""
hermes_routing/classifier.py — Message classification for route selection.
Deterministic rule-based classification with extension points for ML.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from .models import ClassificationConfig, Route
from .contract import Route as ContractRoute

log = logging.getLogger("hermes.routing.classifier")


# Classification rules: (pattern, route, confidence, description)
CLASSIFICATION_RULES = [
    # Code-related patterns
    (r"\b(write|create|implement|debug|fix|refactor|optimize|review)\s+(code|function|class|script|program|algorithm)\b", Route.CODE, 0.9, "code_generation"),
    (r"\b(python|javascript|typescript|rust|go|java|c\+\+|sql|html|css|react|vue|django|flask|fastapi)\b", Route.CODE, 0.7, "code_language"),
    (r"\b(api|endpoint|database|schema|migration|docker|kubernetes|ci/cd|github|gitlab)\b", Route.CODE, 0.6, "devops_code"),
    (r"```[\w]*\n", Route.CODE, 0.95, "code_block"),

    # Reasoning patterns
    (r"\b(step by step|think through|reason|analyze|explain why|prove|derive|logic|deduce)\b", Route.REASONING, 0.85, "reasoning_request"),
    (r"\b(compare|contrast|evaluate|assess|critique|pros and cons|trade.?off)\b", Route.REASONING, 0.75, "analysis_request"),
    (r"\b(why|how does|what if|suppose|hypothesize)\b", Route.REASONING, 0.7, "reasoning_question"),

    # Tool use patterns
    (r"\b(search|lookup|find|browse|fetch|query|api call|function call|tool)\b", Route.TOOL_USE, 0.8, "tool_request"),
    (r"\b(current|latest|recent|today|now|weather|stock|news)\b", Route.TOOL_USE, 0.7, "real_time_data"),

    # Vision patterns
    (r"\b(image|picture|photo|screenshot|diagram|chart|graph|visual|ocr|read.*image)\b", Route.VISION, 0.85, "vision_request"),

    # Embedding patterns
    (r"\b(embed|embedding|vector|similarity|semantic search|retrieve|rag)\b", Route.EMBEDDING, 0.85, "embedding_request"),

    # Local preference patterns
    (r"\b(local|offline|private|no internet|on.device|on-device|local model|ollama)\b", Route.LOCAL, 0.8, "local_preference"),

    # Chat/default patterns (low confidence fallbacks)
    (r"\b(hello|hi|hey|chat|talk|conversation)\b", Route.CHAT, 0.5, "greeting"),
    (r"\b(what|how|when|where|who|why)\b", Route.CHAT, 0.4, "question"),
]


@dataclass
class ClassificationResult:
    route: Route
    confidence: float
    matched_rule: str | None
    matched_pattern: str | None


class Classifier:
    """
    Deterministic rule-based classifier with extension points for ML.
    """

    def __init__(self, config: ClassificationConfig | None = None):
        self.config = config or ClassificationConfig()
        self._rules = CLASSIFICATION_RULES
        self._compiled_rules = [(re.compile(pattern, re.IGNORECASE), route, conf, desc) for pattern, route, conf, desc in self._rules]

    def classify(self, messages: list[dict[str, Any]]) -> ClassificationResult:
        """
        Classify messages to a route.
        Uses the last user message primarily, with context from history.
        """
        if not messages:
            return ClassificationResult(
                route=self.config.fallback_route,
                confidence=0.0,
                matched_rule="empty",
                matched_pattern=None,
            )

        # Get last user message
        last_user_msg = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user_msg = msg.get("content", "")
                break

        if not last_user_msg:
            last_user_msg = messages[-1].get("content", "")

        return self.classify_text(last_user_msg)

    def classify_text(self, text: str) -> ClassificationResult:
        """Classify a single text string."""
        if not text or not text.strip():
            return ClassificationResult(
                route=self.config.fallback_route,
                confidence=0.0,
                matched_rule="empty",
                matched_pattern=None,
            )

        best_route = self.config.fallback_route
        best_confidence = 0.0
        best_rule = None
        best_pattern = None

        for pattern, route, confidence, desc in self._compiled_rules:
            if pattern.search(text):
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_route = route
                    best_rule = desc
                    best_pattern = pattern.pattern

        # Apply threshold
        if best_confidence < self.config.threshold:
            best_route = self.config.fallback_route
            best_confidence = max(best_confidence, 0.3)
            best_rule = "below_threshold_fallback"

        return ClassificationResult(
            route=best_route,
            confidence=best_confidence,
            matched_rule=best_rule,
            matched_pattern=best_pattern,
        )

    async def async_classify(self, messages: list[dict[str, Any]]) -> ClassificationResult:
        """Async version (runs in thread pool for CPU-bound work)."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.classify, messages)

    def add_rule(self, pattern: str, route: Route, confidence: float, description: str) -> None:
        """Add a custom classification rule (for extensions)."""
        compiled = re.compile(pattern, re.IGNORECASE)
        self._compiled_rules.append((compiled, route, confidence, description))
        self._compiled_rules.sort(key=lambda x: x[2], reverse=True)  # Sort by confidence desc

    def get_rules(self) -> list[dict]:
        """Get all classification rules for inspection."""
        return [
            {"pattern": p.pattern, "route": r.value, "confidence": c, "description": d}
            for p, r, c, d in self._compiled_rules
        ]


class MLClassifierMixin:
    """
    Extension point for ML-based classification.
    Implement this interface to add ML classification.
    """

    async def ml_classify(self, messages: list[dict[str, Any]]) -> ClassificationResult | None:
        """
        Override to implement ML classification.
        Return None to fall back to rule-based.
        """
        return None


# For backward compatibility and contract compliance
async def classify(messages: list[dict[str, Any]], config: ClassificationConfig | None = None) -> Route:
    """Standalone classify function matching contract interface."""
    classifier = Classifier(config)
    result = classifier.classify(messages)
    return result.route