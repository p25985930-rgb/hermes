# Deployment Guide — `hermes_routing` plugin

Quick-start for installing the plugin into Hermes Agent, configuring
`router.yaml`, and enabling the local fallback so the system degrades gracefully
when cloud providers are unavailable.

---

## 1. Prerequisites

- Python 3.11+ (plugin tested on 3.11).
- Hermes Agent with plugin support (`hermes.plugins` / `hermes_agent.plugins`
  entry-point discovery).
- API keys for any cloud providers you intend to use, exported as environment
  variables (the plugin reads them by *name* from `router.yaml`, never inline).

## 2. Install the plugin

From the plugin source directory:

```bash
# editable install for development
pip install -e .

# or a pinned build from a wheel
pip install hermes_routing-*.whl
```

The plugin registers itself under the `hermes.plugins` entry-point group as:

```
routing = hermes_routing.plugin:HermesRoutingPlugin
```

Hermes Agent discovers it automatically on next start. No manual registration
call is required.

## 3. Configure `router.yaml`

The plugin loads `router.yaml` from (in order):

1. The path in `plugin.yaml` → `config.config_path` (if set).
2. A `router.yaml` next to the package.
3. The bundled `router.yaml.example` shipped inside the wheel (safe default).

Copy and edit the example:

```bash
cp router.yaml.example router.yaml
```

Minimal provider block — API keys are referenced by env-var *name* and expanded
from `${ENV_VAR}` placeholders at load time:

```yaml
providers:
  openrouter:
    tier: paid
    api_key_env: OPENROUTER_API_KEY
    models: [ "anthropic/claude-3.5-sonnet", "openai/gpt-4o" ]
    base_url: "https://openrouter.ai/api/v1"
  local:
    tier: local
    api_key_env: ""               # local endpoints usually need no key
    base_url: "http://localhost:11434/v1"   # Ollama / OpenVINO serve here
    models: [ "llama3.1:8b" ]
```

Routes and policies are per-route (chat, code, reasoning, vision, tool_use) and
select among the declared providers via balanced / throughput / cost / quality /
latency policies.

> **Security note:** the plugin rewrites only the `model` string on each request.
> It never rewrites `base_url` / `api_key` — endpoint selection stays owned by
> Hermes Core. See `docs/adr/002-safe-routing-enforcement.md`.

## 4. Enable the local fallback (graceful degradation)

The local fallback lets the router keep a request alive on a local model when
*every* cloud provider's circuit breaker is OPEN (e.g. total outage / offline).

1. Run a local OpenAI-compatible endpoint, e.g. Ollama:
   ```bash
   ollama serve
   # and pull a model:  ollama pull llama3.1:8b
   ```
   or an OpenVINO-served endpoint on `http://localhost:11434/v1`.

2. Declare it as a `tier: local` provider in `router.yaml` (see above).

3. Keep `register_live_provider: true` in `plugin.yaml` so Hermes's live model +
   `base_url` is registered as a router provider and shares one consistent
   provider namespace with the circuit breaker.

With this in place, `Router.decide()` will, under total cloud failure, relax the
model constraint and fall back to the local pool automatically — no code or
config change per-incident required.

## 5. Verify the install

```bash
python -c "import hermes_routing; print('ok')"
```

Then start Hermes Agent normally. The plugin's middleware (`llm_request`),
error hook (`api_request_error`), and success hook (`post_api_request`) register
themselves via `register(ctx)`.

To inspect live routing health and circuit-breaker state, use the bundled
diagnostics:

```bash
python scripts/diagnostic_status.py
```

## 6. Upgrade / version notes

- Install from the desired tagged release (e.g. `v5.1.0-stable`).
- The synchronous oracle (`Router.decide()`) is the supported integration seam;
  prefer it over `Router.route()` for middleware use.
- After any config change, the loader hot-reloads `router.yaml`; no restart is
  strictly required for provider/policy edits.

## 7. Troubleshooting

- **Requests not routed / passthrough:** if `decide()` raises, the middleware
  fails open (returns `None`, request untouched). Check logs for routing errors.
- **Local fallback not triggering:** confirm the local provider is `tier: local`
  and reachable at its `base_url`; the circuit breaker only falls back once cloud
  breakers are OPEN.
- **"bound to a different event loop" errors:** should not occur — all breaker
  work runs on the shared `LoopOwner` thread (see
  `docs/adr/001-loopowner-thread-safety.md`). If seen, report it as a regression.
