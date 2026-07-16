"""Live in-process verification of the v3.7.1 watchdog probe."""
import asyncio
import logging

logging.basicConfig(level=logging.WARNING)
from hermes_routing.watchdog import _default_probe, resolve_primary_endpoint
from hermes_routing import __version__

print(f"installed hermes_routing version = {__version__}")
endpoint = resolve_primary_endpoint()
print(f"resolved probe endpoint = {endpoint}")


async def main():
    try:
        result = await _default_probe(endpoint, timeout=5.0)
        print(f"PROBE RESULT = {result!r} (expected True)")
        assert result is True, "probe did not return True"
        print("VERIFY OK: probe returned True without raising")
    except Exception as exc:
        print(f"VERIFY FAIL: probe raised {exc!r}")
        raise


asyncio.run(main())
