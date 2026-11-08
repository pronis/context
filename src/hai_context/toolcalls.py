"""A tool call the local model wrote as text, turned back into a tool call.

Nemotron Nano 3 answers tool calls in the Qwen3-Coder XML format, and now and then leaves
out the opening `<tool_call>`. llama.cpp's parser accepts a bare `<function=name>` opener
only for templates without a `<think>` block (`common/parsers/qwen3-coder.cpp`,
`is_qwen3_coder`), so for Nemotron the call reaches the caller as content: the tool never
runs and the owner reads raw XML. `recover` rebuilds the call the server would have made,
for a reply whose text is nothing but such blocks naming tools the request offered.

shortcut: a whole (non-streamed) reply only, which is every tool request the engine sends
today; a streamed one passes through unchanged. Delete once llama.cpp parses the bare
opener for thinking templates too.
"""

from __future__ import annotations

import json
import re
import uuid

_CALL = re.compile(
    r"(?:<tool_call>\s*)?<function=([\w.-]+)>\s*(.*?)</function>\s*(?:</tool_call>\s*)?", re.DOTALL
)
_PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def offered(payload: object) -> dict[str, dict]:
    """Each offered tool's name and the JSON schema of its parameters."""
    tools = payload.get("tools") if isinstance(payload, dict) else None
    out = {}
    for tool in tools if isinstance(tools, list) else []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            out[function["name"]] = function.get("parameters") or {}
    return out


def _value(raw: str, schema: object) -> object:
    # A string parameter is taken raw, as llama.cpp does; anything else is JSON when it parses.
    if isinstance(schema, dict) and schema.get("type") == "string":
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def recover(answer: bytes, tools: dict[str, dict]) -> bytes | None:
    """The reply with its text tool calls made real, or None when there is nothing to recover."""
    if not tools:
        return None
    try:
        reply = json.loads(answer)
        choice = reply["choices"][0]
        message = choice["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    content = message.get("content")
    if message.get("tool_calls") or not isinstance(content, str) or "<function=" not in content:
        return None
    start = content.find("<function=")
    opener = content.rfind("<tool_call>", 0, start)
    if opener != -1 and not content[opener + len("<tool_call>"):start].strip():
        start = opener
    calls, at = [], start
    for match in _CALL.finditer(content, start):
        if match.start() != at or match.group(1) not in tools:
            return None
        properties = tools[match.group(1)].get("properties") or {}
        arguments = {name: _value(raw, properties.get(name))
                     for name, raw in _PARAM.findall(match.group(2))}
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": match.group(1), "arguments": json.dumps(arguments)}})
        at = match.end()
    if not calls or content[at:].strip():
        return None
    message["content"] = content[:start].strip()  # "" with no prose, as llama-server sends
    message["tool_calls"] = calls
    choice["finish_reason"] = "tool_calls"
    return json.dumps(reply).encode()
