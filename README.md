# Hermes Routing Plugin

Policy-based LLM routing plugin for Hermes Agent. Provides intelligent provider
selection, circuit breakers, hedging, telemetry, and budget enforcement across
multiple LLM providers.

## Features

- **Policy-based routing** — balanced / throughput / cost / quality / latency policies
  per route (chat, code, reasoning, vision, tool_use).
- **Circuit breakers** — per-provider failure detection with OPEN / HALF_OPEN / CLOSED
  states, SQLite-persisted across restarts.
- **Hedging** — fire a parallel fallback request after a latency threshold and return
  the first to complete.
- **Fallback chains** — automatic failover to the next best provider on error.
- **Telemetry** — structured per-request records persisted to SQLite with feedback.
- **Budgets** — daily / monthly spend limits per route.
- **Classification** — heuristic message -> route classifier with configurable rules.

## Installation

```bash
pip install .
```

The plugin registers itself under the `hermes.plugins` entry point group as
`routing = hermes_routing.plugin:HermesRoutingPlugin`, which Hermes Agent discovers
automatically.

## Configuration

Copy `router.yaml.example` to `router.yaml` (or let the plugin use the bundled
default) and adjust providers, routes, and policies. API keys are referenced by
environment-variable name and expanded from `${ENV_VAR}` placeholders at load time:

```yaml
providers:
  openrouter:
    tier: paid
    api_key_env: OPENROUTER_API_KEY
    models: [ "anthropic/claude-3.5-sonnet", "openai/gpt-4o" ]
```

## Usage

```python
from hermes_routing import HermesRoutingPlugin

plugin = HermesRoutingPlugin()
await plugin.initialize()

route = await plugin.classify([{"role": "user", "content": "Write a Python function"}])
health = await plugin.get_provider_health()
```

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

MIT
