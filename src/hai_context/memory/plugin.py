"""Activation shim for OpenJarvis's `[plugins] modules` list.

Name *this* module there (`hai_context.memory.plugin`), not `anneal_backend` —
importing this one launches the anneal MCP server and registers it, which is
exactly the side effect a plugin import is for
(`openjarvis.system.plugins.load_plugins` imports each configured module once
and treats a failure as a startup warning, never fatal). `anneal_backend` on
its own does nothing until something calls `register()`, which is what keeps
it safe to import from hai-context's own tests.

The launch command and the `openjarvis:<operator>` tag are both
environment-driven so a deployment never has to fork this file to point at
its own anneal instance — see `examples/memory.toml`.
"""

from __future__ import annotations

import os
import shlex

from hai_context.memory.anneal_backend import register
from hai_context.memory.memoryfield import register_from_env

DEFAULT_COMMAND = "anneal-memory serve --stdio"


def _client() -> object:
    from openjarvis.mcp.client import MCPClient
    from openjarvis.mcp.transport import StdioTransport

    command = os.environ.get("HAI_ANNEAL_MCP_COMMAND", DEFAULT_COMMAND)
    transport = StdioTransport(shlex.split(command))
    client = MCPClient(transport)
    client.initialize()
    return client


register(_client(), operator=os.environ.get("HAI_ANNEAL_OPERATOR", "sdk"))
# The memoryfield tier rides the same plugin import: one module to name in
# `[plugins] modules`, one key each in MemoryRegistry. Silently skipped when
# HAI_MEMORYFIELD_ROOT is unset, so an anneal-only deployment is unaffected.
register_from_env()
