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

from hai_context.modeltier import FULL, tier_for
from hai_context.policy import SECTIONS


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


__all__ = ["compact_instructions"]
