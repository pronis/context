"""One compacted retry on an upstream context-length error (B3's loud failure applies
only if this doesn't get the request through): every tool result forced into an
artifact preview (B1) regardless of size, every tool schema down to a name and one
line (B2), and one more attempt — not a policy decision, a last resort before giving up.
"""

from __future__ import annotations

import json
import re

from pronis_context.artifacts import squeeze_tool_messages, with_fetch_tool
from pronis_context.tokenjuice import JuiceStash
from pronis_context.toolschemas import compact_tools

# Enough of the wording real upstreams use (llama.cpp, vLLM, OpenAI-compatible servers)
# to catch a context-length rejection without hard-coding every vendor's own error code
# — a false negative here just means the caller sees the raw upstream error instead.
CONTEXT_LENGTH_PATTERNS = (
    re.compile(r"context.{0,20}length", re.IGNORECASE),
    re.compile(r"context.{0,20}size", re.IGNORECASE),
    re.compile(r"context.{0,20}window", re.IGNORECASE),
    re.compile(r"exceeds? (?:the )?(?:available )?context", re.IGNORECASE),
    re.compile(r"too many tokens", re.IGNORECASE),
    re.compile(r"maximum context", re.IGNORECASE),
)

# The statuses worth reading the body for at all; anything else is never a context
# rejection and is passed through unread, as before.
CONTEXT_LENGTH_STATUSES = (400, 413)


def is_context_length_error(status_code: int, body: bytes) -> bool:
    if status_code not in CONTEXT_LENGTH_STATUSES:
        return False
    text = body.decode("utf-8", "replace")
    return any(pattern.search(text) for pattern in CONTEXT_LENGTH_PATTERNS)


def compact_body(body: bytes, stash: JuiceStash) -> bytes:
    """Everything B1 and B2 can take off a chat-completions request body, applied at
    once: unchanged if the body isn't the JSON object we expect, or carries neither
    `messages` nor `tools` to compact."""
    try:
        payload = json.loads(body)
    except ValueError:
        return body
    if not isinstance(payload, dict):
        return body
    messages = payload.get("messages")
    squeezed_any = False
    if isinstance(messages, list):
        messages, squeezed_any = squeeze_tool_messages(messages, stash, floor=0)
        payload["messages"] = messages
    else:
        messages = []
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        if squeezed_any:
            tools = with_fetch_tool(tools)
        # No active skills passed, and `force` so a request that has landed no tool
        # call yet compacts too: this is the last resort, everything compacts.
        payload["tools"] = compact_tools(tools, [], force=True)
    return json.dumps(payload).encode()


__all__ = ["CONTEXT_LENGTH_STATUSES", "compact_body", "is_context_length_error"]
