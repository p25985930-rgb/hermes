# ADR 002 — Rewrite `model`, Never `base_url` (the Security Boundary)

- **Status:** Accepted
- **Date:** 2026-07-17
- **Deciders:** hermes_routing maintainers
- **Tags:** security, routing, provider-selection, trust-boundary

## Context

`hermes_routing` sits between Hermes Core and the upstream LLM providers. It must
choose *which* provider/model a request should use (policy scoring, circuit
breaker gating, budget enforcement) while **never** being able to redirect the
user's traffic to an attacker-controlled or unintended endpoint.

The integration seam is `adapter.py`: Hermes calls `llm_request_middleware`,
which consults the synchronous oracle `Router.decide()` and returns the (otherwise
unchanged) request. The actual HTTP call is performed by Hermes Core (or, in
self-contained mode, by `provider_gateway.py`) — **not** by the routing decision.

Two ways the plugin could express a routing choice:

1. **Rewrite the destination** — change `base_url` / `api_key` so the request is
   sent to a different endpoint.
2. **Rewrite only the `model`** — keep the destination owned by Hermes Core, and
   merely select which model the already-trusted endpoint should serve.

Option 1 is dangerous: if the plugin could rewrite `base_url`, a compromised or
buggy routing config, a poisoned provider entry, or a circuit-breaker fallback
could silently exfiltrate requests to an arbitrary host — crossing the trust
boundary between "which model" and "which endpoint."

## Decision

The plugin **only rewrites `request["model"]`** (and sets a transient
`_routed_by_plugin` marker). It **never** mutates `base_url` or `api_key`.
Endpoint selection stays owned exclusively by Hermes Core.

This is enforced as a hard invariant:

- `Router._select_provider_sync` (router.py:975) — circuit breaker is the
  *authority* over which providers may be selected; OPEN breakers are skipped
  before scoring, so `decide()` never returns a dead endpoint.
- When the breaker-gated, model-filtered pool is exhausted (e.g. every cloud
  provider OPEN), the oracle relaxes the **model** constraint and falls back to a
  *local* route pool — keeping the request alive on the local endpoint. This
  changes only the *model* the request is rewritten to, "never the destination
  endpoint (`base_url` / `api_key`). Endpoint selection stays owned by Hermes
  Core" (router.py:982-985).
- `decide()` returns a `Decision` carrying `provider`, `model`, `base_url`,
  `api_key_env` (router.py:963) — but the adapter uses only the `model` for the
  rewrite; `base_url`/`api_key_env` are informational and sourced from the
  already-trusted Hermes provider namespace.

`register_live_provider: true` (plugin.yaml:24) means Hermes's current model +
base_url is registered as a router provider, so decisions and circuit-breaker
feedback share one consistent, Core-owned provider namespace.

## Consequences

**Positive**
- A clear, auditable security boundary: the plugin can never redirect traffic to
  an endpoint outside Hermes Core's configured providers.
- Fail-open is safe: if `decide()` raises, the middleware returns `None`
  (passthrough, request untouched) — the request still goes to the user's
  configured endpoint.
- Local-first fallback under total cloud outage cannot leak requests off-box; it
  only selects a local model on an already-trusted local `base_url`.

**Negative / trade-offs**
- The plugin cannot implement provider-level "send this to a different host"
  routing; all multi-endpoint routing must be expressed through Hermes Core's
  provider configuration. This is accepted — the trust boundary is worth more
  than the convenience.
- Model names must be expressible on the chosen provider (the oracle cannot
  invent a `base_url` to host a model that the endpoint doesn't serve).

## Confirmation (evidence)

- `router.py:975-985` — `v3.0 (safe enforcement)` comment block: circuit breaker
  is the authority; fallback "only changes the *model* … never the destination
  endpoint (`base_url` / `api_key`). Endpoint selection stays owned by Hermes
  Core."
- `router.py:963-970` — `Decision` carries `base_url`/`api_key_env` but the
  adapter seam only rewrites `model`.
- `RELEASE_NOTES.md:46-50` — "rewrite only `request["model"]`, set a transient
  `_routed_by_plugin` marker → return the (otherwise unchanged) request."
- `plugin.yaml:20-24` — `register_live_provider: true` keeps the provider
  namespace Core-owned.
