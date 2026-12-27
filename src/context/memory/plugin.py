"""Activation shim for OpenJarvis's `[plugins] modules` list.

Name *this* module there (`context.memory.plugin`), not `anneal_backend` —
importing this one registers the memory tiers and, while the Dreaming addon is on,
launches the anneal MCP server, which is exactly the side effect a plugin import is for
(`openjarvis.system.plugins.load_plugins` imports each configured module once
and treats a failure as a startup warning, never fatal). `anneal_backend` on
its own does nothing until something calls `register()`, which is what keeps
it safe to import from context's own tests.

The launch command and the `openjarvis:<operator>` tag are both
environment-driven so a deployment never has to fork this file to point at
its own anneal instance — see `examples/memory.toml`.

`PRONIS_ANNEAL_MCP_COMMAND` has no default on purpose. A bare `anneal-memory
serve` opens the store anneal picks for itself, which on a developer's box is
the one their editor's own MCP server is already holding: a second process on
that SQLite file unlinks the WAL the first one is writing through, and every
write after that lands in a dead inode while both keep reporting success. A
deployment that has not said which store is its own does not get one.
"""

from __future__ import annotations

import shlex

from context import pronis
from context.memory.anneal_backend import register
from context.memory.composite import register as register_composite
from context.memory.memoryfield import register_from_env

#: The shape a deployment sets `PRONIS_ANNEAL_MCP_COMMAND` to. `--db` is a global
#: flag and comes *before* the subcommand; there is no `--stdio` (anneal 0.9.9,
#: which this was checked against on 2026-09-08 — the string named here before
#: that was rejected outright by the binary's own argument parser).
COMMAND_SHAPE = "anneal-memory --db <path to this deployment's store> serve"


def _client() -> object:
    from openjarvis.mcp.client import MCPClient
    from openjarvis.mcp.transport import StdioTransport

    command = pronis.env("PRONIS_ANNEAL_MCP_COMMAND")
    if not command:
        raise RuntimeError(
            "PRONIS_ANNEAL_MCP_COMMAND is unset: this plugin will not guess an anneal store. "
            f"Set it to {COMMAND_SHAPE}"
        )
    transport = StdioTransport(shlex.split(command))
    client = MCPClient(transport)
    client.initialize()
    return client


# The memoryfield tier rides the same plugin import: one module to name in
# `[plugins] modules`, one key each in MemoryRegistry. Silently skipped when
# PRONIS_MEMORYFIELD_ROOT is unset, so an anneal-only deployment is unaffected.
register_from_env()
# The `composite` backend over all three tiers, for `[memory] default_backend`.
# It resolves whichever tiers exist when it is created, so it is registered
# unconditionally — see composite.py.
register_composite()
# Last, so an anneal that is missing or will not start costs only its own tier: the import
# still fails, which the engine reports, with the two above already registered. Not started
# at all unless the owner has the Dreaming addon on.
if pronis.addon_on("dreaming"):
    register(_client(), operator=pronis.env("PRONIS_ANNEAL_OPERATOR", "sdk"))
