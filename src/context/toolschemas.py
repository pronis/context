"""Progressive tool schema loading (B2): tools group into skills by name — the part
before the first "__" (MCP-style, e.g. `git__commit`), or the whole name when there is
none. A tool keeps its full schema until it has itself been called in this request's own
history; then its description is cut to the first line, unless the latest user turn
plainly names its skill. Its `parameters` always stay: without them the second call came
back as `{}` (2026-12-22, one real call per tool and then hundreds of empty ones). A
sibling's call never compacts it (D.37, amended).

Compaction starts only once this request's history carries a tool call of its own. A
model that has never been handed a schema cannot call the tool it names correctly:
measured 2026-09-18, the same request that produced `read_file {"path": "greet.py"}`
straight at llama-server produced `read_file {}` through here, because the name it was
given carried no parameters. So the first call of a request crosses in full and the
saving begins from the second, where there is a landed call to expand from.

Stateless on purpose: an OpenAI-compatible client resends its whole history every call
(scroll.py, "session key, and where it can diverge"), so "used this session" is read
straight off the request in front of us rather than kept in server-side state that could
drift from what the client thinks it sent.
"""

from __future__ import annotations

from context.scroll import message_text

SKILL_SEP = "__"


def skill_of(tool_name: str) -> str:
    return tool_name.split(SKILL_SEP, 1)[0] if SKILL_SEP in tool_name else tool_name


def _one_line(description: str) -> str:
    return description.strip().split("\n", 1)[0].strip()


def _called_tools(messages: list[dict]) -> set[str]:
    used: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool" and message.get("name"):
            used.add(message["name"])
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            if name:
                used.add(name)
    return used


def _mentioned_skills(messages: list[dict], skills: set[str]) -> set[str]:
    """Skills the latest user turn plainly names, by a case-insensitive substring match —
    good enough to let a first call through in full without waiting for one to land."""
    latest_user = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None
    )
    if latest_user is None:
        return set()
    text = message_text(latest_user).lower()
    return {skill for skill in skills if skill and skill.lower() in text}


def compact_tools(
    tools: list[dict] | None, messages: list[dict], *, force: bool = False
) -> list[dict] | None:
    """`tools` as the model should see them this turn: a tool already called, and not
    named by the latest user turn, keeps its parameters and the first line of its description.

    `force` cuts every tool to a name and that line, called or not, even in a request that has
    landed no tool call yet — `retry.py`'s last resort, where the alternative to a blind call is
    no answer at all.
    """
    if not tools:
        return tools
    called = _called_tools(messages)
    if not called and not force:
        return tools
    skills = {
        skill_of(t.get("function", {}).get("name", ""))
        for t in tools
        if isinstance(t, dict) and t.get("type") == "function"
    }
    mentioned = _mentioned_skills(messages, skills)
    out = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            out.append(tool)
            continue
        function = tool.get("function") or {}
        name = function.get("name", "")
        # A tool is compacted only once it has itself been called (D.37, amended
        # 2026-10-21): a sibling's call must not strip a schema still to be used.
        if skill_of(name) in mentioned or (name not in called and not force):
            out.append(tool)
            continue
        kept = {"name": name} if force else function
        line = _one_line(function.get("description", ""))
        out.append({"type": "function", "function": {**kept, "description": line}})
    return out


__all__ = ["compact_tools", "skill_of"]
