"""Artifacts (B1): a tool result over a configurable size lives outside the window as
its own stashed original — a bounded preview and a marker in the window, the byte-exact
content reachable by a ranged fetch. Built on TokenJuice's own stash (B4's pre-prune
uses the same primitive with a fixed floor for what the scroll tracks); the addition
here is a configurable floor and a callable tool schema, so a model that reads a marker
can fetch more of it itself instead of a human doing it over HTTP by hand.
"""

from __future__ import annotations

from pronis_context.scroll import message_text
from pronis_context.tokenjuice import FLOOR_BYTES, JuiceStash, squeeze

FETCH_ARTIFACT_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_artifact",
        "description": (
            "Fetch a tool result stashed outside the window, whole or by byte range — "
            "call this with the digest from a ⟦tj:<digest>⟧ marker."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "digest": {"type": "string", "description": "the 64-hex digest from the marker"},
                "start": {"type": "integer", "description": "first byte, inclusive (default 0)"},
                "end": {"type": "integer", "description": "last byte, exclusive (default: end)"},
            },
            "required": ["digest"],
        },
    },
}


def squeeze_tool_messages(
    messages: list[dict], stash: JuiceStash, floor: int = FLOOR_BYTES
) -> tuple[list[dict], bool]:
    """Every tool-role message over `floor` bytes becomes its squeezed preview; anything
    at or under it, and every other role, passes through untouched. Returns the new list
    and whether anything was actually squeezed, so a caller knows whether to offer the
    fetch tool at all.
    """
    changed = False
    out: list[dict] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            out.append(message)
            continue
        text = message_text(message)
        squeezed = squeeze(text, stash, floor=floor)
        if squeezed != text:
            changed = True
            message = {**message, "content": squeezed}
        out.append(message)
    return out, changed


def with_fetch_tool(tools: list[dict] | None) -> list[dict]:
    """`tools` plus the ranged-fetch tool, added once — a caller already carrying it
    (a second squeeze pass in the same request) does not get a duplicate schema."""
    tools = list(tools or [])
    name = FETCH_ARTIFACT_TOOL["function"]["name"]
    already = any(
        isinstance(t, dict) and t.get("function", {}).get("name") == name for t in tools
    )
    if not already:
        tools.append(FETCH_ARTIFACT_TOOL)
    return tools


__all__ = ["FETCH_ARTIFACT_TOOL", "squeeze_tool_messages", "with_fetch_tool"]
