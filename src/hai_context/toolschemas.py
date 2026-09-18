"""Progressive tool schema loading (B2): tools group into skills by name — the part
before the first "__" (MCP-style, e.g. `git__commit`), or the whole name when there is
none. A skill already used somewhere in this request's own history, or one the latest
user turn plainly names, is sent in full; every other skill's tools keep only a name and
the first line of their description — no parameters — until the model actually calls
one, which is how full schemas come back for the rest of the session.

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

from hai_context.scroll import message_text

SKILL_SEP = "__"


def skill_of(tool_name: str) -> str:
    return tool_name.split(SKILL_SEP, 1)[0] if SKILL_SEP in tool_name else tool_name


def _one_line(description: str) -> str:
    return description.strip().split("\n", 1)[0].strip()


def _used_skills(messages: list[dict]) -> set[str]:
    used: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool" and message.get("name"):
            used.add(skill_of(message["name"]))
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            if name:
                used.add(skill_of(name))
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
    """`tools` as the model should see them this turn: matched or already-used skills
    stay whole, the rest keep only a name and the first line of their description.

    `force` compacts even a request that has landed no tool call yet — `retry.py`'s
    last resort, where the alternative to a blind call is no answer at all.
    """
    if not tools:
        return tools
    used = _used_skills(messages)
    if not used and not force:
        return tools
    skills = {
        skill_of(t.get("function", {}).get("name", ""))
        for t in tools
        if isinstance(t, dict) and t.get("type") == "function"
    }
    active = used | _mentioned_skills(messages, skills)
    out = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            out.append(tool)
            continue
        function = tool.get("function") or {}
        name = function.get("name", "")
        if skill_of(name) in active:
            out.append(tool)
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": _one_line(function.get("description", "")),
                },
            }
        )
    return out


__all__ = ["compact_tools", "skill_of"]
