"""
hermes_routing/provider_gateway.py — Async HTTP gateway for all provider calls.
Only this module performs HTTP requests.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ProviderHealth,
    ProviderSpec,
    StreamChoice,
    Usage,
)
from .models import TokenUsage, ErrorDetail

log = logging.getLogger("hermes.routing.provider_gateway")


class ProviderGatewayError(Exception):
    """Base exception for provider gateway errors."""
    def __init__(self, message: str, provider: str, error_code: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.provider = provider
        self.error_code = error_code
        self.retryable = retryable


class ProviderUnavailableError(ProviderGatewayError):
    """Provider is unavailable (circuit open, etc)."""
    def __init__(self, provider: str, retry_after: float | None = None):
        super().__init__(f"Provider {provider} unavailable", provider, "UNAVAILABLE", retryable=True)
        self.retry_after = retry_after


class ProviderAPIError(ProviderGatewayError):
    """Provider returned an API error."""
    def __init__(self, provider: str, status_code: int, message: str, retryable: bool = False):
        super().__init__(message, provider, f"HTTP_{status_code}", retryable)
        self.status_code = status_code


class ProviderTimeoutError(ProviderGatewayError):
    """Provider request timed out."""
    def __init__(self, provider: str, timeout: float):
        super().__init__(f"Provider {provider} timed out after {timeout}s", provider, "TIMEOUT", retryable=True)
        self.timeout = timeout


@dataclass
class ProviderCallResult:
    """Result of a provider call."""
    provider: str
    model: str
    response: ChatCompletionResponse | None = None
    stream: AsyncIterator[StreamChoice] | None = None
    error: ProviderGatewayError | None = None
    latency_ms: float = 0.0
    tokens: TokenUsage | None = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)

    @property
    def success(self) -> bool:
        return self.error is None and (self.response is not None or self.stream is not None)


class ProviderGateway:
    """
    Async HTTP gateway for all provider communications.
    Uses a shared httpx.AsyncClient with connection pooling.
    """

    def __init__(
        self,
        timeout: float = 60.0,
        max_connections: int = 100,
        max_keepalive: int = 20,
        default_headers: dict[str, str] | None = None,
    ):
        self.timeout = httpx.Timeout(timeout, connect=10.0)
        self._limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_keepalive)
        self._default_headers = default_headers or {"User-Agent": "Hermes-Routing/1.0"}
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()
        self._health_cache: dict[str, ProviderHealth] = {}
        self._health_lock = asyncio.Lock()

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create shared AsyncClient."""
        async with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.AsyncClient(
                    timeout=self.timeout,
                    limits=self._limits,
                    headers=self._default_headers,
                    follow_redirects=True,
                )
            return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        async with self._lock:
            if self._client and not self._client.is_closed:
                await self._client.aclose()
                self._client = None

    async def __aenter__(self) -> ProviderGateway:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    def _build_headers(self, provider: ProviderSpec, api_key: str | None) -> dict[str, str]:
        """Build request headers for a provider."""
        headers = dict(self._default_headers)
        if provider.headers:
            headers.update(provider.headers)
        if api_key:
            # Most providers use Bearer token
            if provider.name == "openrouter":
                headers["Authorization"] = f"Bearer {api_key}"
            else:
                headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _get_api_key(self, provider: ProviderSpec) -> str | None:
        """Get API key from environment."""
        if not provider.api_key_env:
            return None
        import os
        return os.environ.get(provider.api_key_env)

    async def _request(
        self,
        method: str,
        url: str,
        provider: ProviderSpec,
        api_key: str | None,
        json_data: dict | None = None,
        stream: bool = False,
    ) -> httpx.Response:
        """Make HTTP request with error handling."""
        client = await self._get_client()
        headers = self._build_headers(provider, api_key)

        try:
            response = await client.request(
                method, url, headers=headers, json=json_data, timeout=self.timeout
            )
            return response
        except httpx.TimeoutException as e:
            raise ProviderTimeoutError(provider.name, self.timeout.read or 60.0) from e
        except httpx.ConnectError as e:
            raise ProviderUnavailableError(provider.name) from e
        except httpx.HTTPError as e:
            raise ProviderGatewayError(f"HTTP error: {e}", provider.name, "HTTP_ERROR") from e

    async def chat_completion(
        self,
        provider: ProviderSpec,
        model: str,
        request: ChatCompletionRequest,
        stream: bool = False,
    ) -> ProviderCallResult:
        """Execute chat completion request."""
        start = time.perf_counter()
        request_id = str(uuid.uuid4())[:8]
        api_key = self._get_api_key(provider)

        # Build request payload
        payload = request.model_dump(exclude_none=True, mode="json")
        payload["model"] = model
        payload["stream"] = stream

        url = f"{provider.base_url.rstrip('/')}/chat/completions"

        log.debug(f"[{request_id}] Calling {provider.name}/{model} (stream={stream})")

        try:
            response = await self._request("POST", url, provider, api_key, json_data=payload, stream=stream)
            latency_ms = (time.perf_counter() - start) * 1000

            if response.status_code >= 400:
                error_text = await response.aread()
                try:
                    error_data = response.json()
                    error_msg = error_data.get("error", {}).get("message", error_text.decode())
                except Exception:
                    error_msg = error_text.decode()

                retryable = response.status_code in (429, 500, 502, 503, 504)
                raise ProviderAPIError(provider.name, response.status_code, error_msg, retryable)

            if stream:
                return ProviderCallResult(
                    provider=provider.name,
                    model=model,
                    stream=self._stream_response(response, request_id),
                    latency_ms=latency_ms,
                    request_id=request_id,
                )

            data = response.json()
            latency_ms = (time.perf_counter() - start) * 1000

            # Parse response
            chat_response = ChatCompletionResponse(
                id=data.get("id", request_id),
                object=data.get("object", "chat.completion"),
                created=data.get("created", int(time.time())),
                model=data.get("model", model),
                choices=[
                    StreamChoice(
                        index=c.get("index", 0),
                        message=c.get("message", {}),
                        finish_reason=c.get("finish_reason", "stop"),
                    )
                    for c in data.get("choices", [])
                ],
                usage=Usage(
                    prompt_tokens=data.get("usage", {}).get("prompt_tokens", 0),
                    completion_tokens=data.get("usage", {}).get("completion_tokens", 0),
                    total_tokens=data.get("usage", {}).get("total_tokens", 0),
                ) if data.get("usage") else None,
            )

            tokens = TokenUsage(
                prompt_tokens=chat_response.usage.prompt_tokens if chat_response.usage else 0,
                completion_tokens=chat_response.usage.completion_tokens if chat_response.usage else 0,
                total_tokens=chat_response.usage.total_tokens if chat_response.usage else 0,
            )

            return ProviderCallResult(
                provider=provider.name,
                model=model,
                response=chat_response,
                latency_ms=latency_ms,
                tokens=tokens,
                request_id=request_id,
            )

        except ProviderGatewayError:
            raise
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            log.error(f"[{request_id}] Provider {provider.name} error: {e}")
            return ProviderCallResult(
                provider=provider.name,
                model=model,
                error=ProviderGatewayError(str(e), provider.name, "UNKNOWN", retryable=True),
                latency_ms=latency_ms,
                request_id=request_id,
            )

    async def _stream_response(
        self, response: httpx.Response, request_id: str
    ) -> AsyncIterator[StreamChoice]:
        """Parse streaming SSE response."""
        async for line in response.aiter_lines():
            if not line or line.strip() == "data: [DONE]":
                continue
            if line.startswith("data: "):
                import json
                try:
                    data = json.loads(line[6:])
                    for choice in data.get("choices", []):
                        yield StreamChoice(
                            index=choice.get("index", 0),
                            delta=choice.get("delta", {}),
                            finish_reason=choice.get("finish_reason"),
                        )
                except json.JSONDecodeError:
                    continue

    async def health_check(self, provider: ProviderSpec, force: bool = False) -> ProviderHealth:
        """Check provider health with caching."""
        async with self._health_lock:
            if not force and provider.name in self._health_cache:
                cached = self._health_cache[provider.name]
                # Cache for 30 seconds
                if time.time() - cached.last_check < 30:
                    return cached

        api_key = self._get_api_key(provider)
        url = f"{provider.base_url.rstrip('/')}/models"
        start = time.perf_counter()

        try:
            response = await self._request("GET", url, provider, api_key)
            latency_ms = (time.perf_counter() - start) * 1000

            if response.status_code < 400:
                health = ProviderHealth(
                    provider=provider.name,
                    healthy=True,
                    latency_ms=latency_ms,
                    last_check=time.time(),
                )
            else:
                health = ProviderHealth(
                    provider=provider.name,
                    healthy=False,
                    latency_ms=latency_ms,
                    last_check=time.time(),
                    error=f"HTTP {response.status_code}",
                )
        except ProviderTimeoutError as e:
            health = ProviderHealth(
                provider=provider.name,
                healthy=False,
                latency_ms=(time.perf_counter() - start) * 1000,
                last_check=time.time(),
                error=f"Timeout: {e}",
            )
        except ProviderUnavailableError as e:
            health = ProviderHealth(
                provider=provider.name,
                healthy=False,
                latency_ms=(time.perf_counter() - start) * 1000,
                last_check=time.time(),
                error=f"Unavailable: {e}",
            )
        except Exception as e:
            health = ProviderHealth(
                provider=provider.name,
                healthy=False,
                latency_ms=(time.perf_counter() - start) * 1000,
                last_check=time.time(),
                error=str(e),
            )

        async with self._health_lock:
            self._health_cache[provider.name] = health

        return health

    async def list_models(self, provider: ProviderSpec) -> list[str]:
        """List available models from provider."""
        api_key = self._get_api_key(provider)
        url = f"{provider.base_url.rstrip('/')}/models"

        try:
            response = await self._request("GET", url, provider, api_key)
            if response.status_code < 400:
                data = response.json()
                return [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        except Exception as e:
            log.warning(f"Failed to list models from {provider.name}: {e}")

        return list(provider.models)

    def get_cached_health(self, provider: str) -> ProviderHealth | None:
        """Get cached health without forcing refresh."""
        return self._health_cache.get(provider)