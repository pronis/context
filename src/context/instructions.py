"""Instruction-block detail tiering: a third outbound rewrite alongside
`toolschemas.compact_tools` and `refine_outgoing_prompt`, at the same app.py call site.

A caller-marked instruction block — a message with `name` set to one of
`policy.SECTIONS`, which `policy.section_of` already routes — renders at the tier
`modeltier.tier_for(model)` resolves to for the model serving this request. TERSE
keeps only the block's first line: the same name-plus-first-line split
`toolschemas.compact_tools` already proved for tool descriptions, so the concept
name stays a legible retrieval key rather than becoming squeezed prose (a measured
7-11% ceiling with grammar damage — see `~/.claude` memory
`caveman-compress-weak-on-dense-files`). FULL passes every block through unchanged.

Selecting *which* instructions are needed is out of scope: this only renders the
blocks the caller already marked, at the tier the model resolves to.
"""

from __future__ import annotations

from typing import Any

from pronis_context.modeltier import FULL, tier_for
from pronis_context.policy import SECTIONS


def _first_line(content: str) -> str:
    return content.strip().split("\n", 1)[0].strip()


def compact_instructions(messages: list[dict] | None, model: str | None) -> list[dict] | None:
    """`messages` as the model should see them this turn: every caller-marked
    instruction block keeps only its first line at the terse tier; unchanged at the
    full tier, including for a model this proxy does not recognize."""
    if not messages or tier_for(model) == FULL:
        return messages
    out = []
    changed = False
    for message in messages:
        if not isinstance(message, dict) or message.get("name") not in SECTIONS:
            out.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, str):
            out.append(message)
            continue
        terse = _first_line(content)
        if terse == content:
            out.append(message)
            continue
        out.append({**message, "content": terse})
        changed = True
    return out if changed else messages


def stamp_system(messages: Any, line: str) -> Any:
    """`messages` with `line` at the end of the first system message (one is added when
    there is none), so the cached start of the prompt stays the same. Never mutates."""
    if not isinstance(messages, list) or not messages:
        return messages
    first = messages[0]
    if isinstance(first, dict) and first.get("role") == "system":
        content = first.get("content")
        if isinstance(content, str):
            return [{**first, "content": f"{content}\n\n{line}"}, *messages[1:]]
        if isinstance(content, list):
            return [{**first, "content": [*content, {"type": "text", "text": line}]},
                    *messages[1:]]  # fmt: skip
        return messages
    return [{"role": "system", "content": line}, *messages]


def owner_where_line(model: str, place: str) -> str:
    """The line that tells the owner's chat model what it is and where this answer runs:
    the engine cannot know, since hai-context picks the lane after the engine asks."""
    return f"Where you run: your model is {model}, running on {place}."


__all__ = ["compact_instructions", "owner_where_line", "stamp_system"]
