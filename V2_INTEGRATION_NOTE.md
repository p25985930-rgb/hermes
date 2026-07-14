# Hermes Routing Plugin — Future v2 Brain-Router Integration Note

Status: DOCUMENTATION ONLY. No code in this file is executed. No plugin-loading
behaviour was changed in v1.2. This describes what would be required for a future
v2 where every Hermes request passes through the `hermes_routing` Brain Router.

## Verified root cause of current inertness (v1.2 audit)

The `hermes_routing` wheel is installed and registers a correct entry point, but
Hermes core does NOT call it today. Two independent reasons, both confirmed in
source:

1. **Opt-in allow-list not satisfied.**
   - Pip plugins are discovered via the `hermes_agent.plugins` entry-point group
     (`hermes_cli/plugins.py:215` → `ENTRY_POINTS_GROUP = "hermes_agent.plugins"`).
   - The installed wheel's `entry_points.txt` declares
     `hermes_agent.plugins = hermes_routing.adapter:register` — correct group.
   - Plugins are **opt-in**: the loader only loads a plugin whose name is in
     `plugins.enabled` in config.yaml (`hermes_cli/plugins.py:1409-1423`):
     ```python
     is_enabled = (enabled is not None
                   and (lookup_key in enabled or manifest.name in enabled))
     if not is_enabled:
         loaded = LoadedPlugin(manifest=manifest, enabled=False)
         loaded.error = "not enabled in config (run `hermes plugins enable {}` ...)"
         continue
     ```
   - `_get_enabled_plugins()` (`plugins.py:241`) returns `None` when the
     `plugins.enabled` key is absent. `None` → `is_enabled = False` → plugin is
     recorded as `enabled=False` and never imported.
   - The active config (`~/.hermes/profiles/default/config.yaml`) has **no**
     `plugins:` block at all, so `plugins.enabled` is absent → `hermes_routing`
     is skipped every startup.
   - The grandfathering migration that would auto-populate `plugins.enabled`
     (`config.py:5623-5686`, version 20→21) only runs when `current_ver < 21`.
     The active config is `version: 33`, so that migration already ran long ago
     and never sets `plugins.enabled`. Hence the plugin stays off.

2. **Even if loaded, it registers no execution hook.**
   - `hermes_routing/adapter.py:register(ctx)` defines only `register` — it does
     NOT call `ctx.register_hook("pre_llm_call", ...)` or any other lifecycle
     hook (`adapter.py:166` `llm_request_middleware` is an internal function,
     never wired to `ctx`). The Hermes integration seam is the hook system
     (`pre_llm_call`, `post_tool_call`, `pre_gateway_dispatch` — see
     `hermes_cli/plugins.py` `VALID_HOOKS`). Without a registered hook, loading
     the plugin produces zero routing effect.

Conclusion: making the Brain Router effective requires BOTH (a) enabling it and
(b) giving it a hook — neither of which v1.2 touches.

## What v2 would require (design sketch, not implemented)

1. **Enable the plugin.**
   Add to the active profile config:
   ```yaml
   plugins:
     enabled:
       - hermes_routing
   ```
   (Equivalent to `hermes plugins enable hermes_routing`.)

2. **Wire a `pre_llm_call` hook in `adapter.register(ctx)`.**
   The hook receives the outgoing request (model, messages, tools, …) and may
   rewrite it. The existing internal `llm_request_middleware()` already does the
   capability-classify → `CapabilityRouter.resolve()` → model-rewrite logic; it
   just needs to be bound to the hook:
   ```python
   def register(ctx):
       ctx.register_hook("pre_llm_call", _pre_llm_call_hook)
   ```
   where `_pre_llm_call_hook` adapts the current `llm_request_middleware` signature
   to the hook contract.

3. **Resolve the core-vs-plugin boundary.**
   Hermes core currently resolves `model.default` / `delegation.model` /
   `worker_model` / `auxiliary.compression.model` *before* any plugin runs
   (in `hermes_cli/config.py` and `agent/agent_init.py`). For the Brain Router to
   be the single authority, the `pre_llm_call` hook must run early enough to
   override the already-resolved model. The hook contract supports returning a
   rewritten request, so this is feasible — but it must be verified that the hook
   fires before the client is built (the adapter deliberately does NOT inject
   `base_url`/`api_key` because Hermes builds the client at client-build time;
   the router's role is model-string + circuit-breaker gating + observability).

4. **Keep `contract.py` frozen.**
   v2 must still route through the frozen `Route` enum internally (Phase 1 already
   established capabilities as a layer above `Route`). No public API changes.

5. **Tests / safety.**
   Add a `pre_llm_call` integration test that asserts the hook rewrites the model
   for each capability, and a fallback test when the plugin is disabled (legacy
   path unchanged). Add a startup diagnostic confirming the hook is registered.

## Out of scope for v1.2 (explicitly deferred)

- Moving Hermes execution through the Brain Router.
- Adding `pre_llm_call`.
- Redesigning plugin loading.
- Modifying plugin contracts.

These remain v2 work items, documented here so the future integrator has the
exact seam locations (file:line) without re-auditing.
