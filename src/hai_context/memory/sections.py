"""The part of a page that is for the work at hand (DECISIONS D.84).

A heading whose whole text is a comma list of tags (`### Code`, `### Research,
Owner`) marks the block under it, down to the next heading of the same level or
above. Five tags name a kind of work; at most one more, `Owner` or `Trusted`,
says who may read it. An untagged block is for every kind and every reader.

This is `machine/alignment/compose.py`'s `select`, restated rather than
imported: sidecars integrate over the wire, not over cross-repo imports.
`tests/test_sections.py` runs both over the same texts and fails on any
difference, so the two parsers cannot drift apart.
"""

from __future__ import annotations

import re

KINDS = ("code", "research", "reasoning", "human", "memory")
READERS = ("owner", "trusted")
TAGS = KINDS + READERS

HEADING = re.compile(r"^(#{2,6})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def tags_of(heading: str) -> frozenset[str] | None:
    """The tags a heading's text names, or None when it is an ordinary heading."""
    names = [n.strip().lower() for n in heading.split(",")]
    if not names or any(n not in TAGS for n in names):
        return None
    if sum(n in READERS for n in names) > 1:
        raise ValueError(f"heading {heading!r} names two readers; one of {list(READERS)} at most")
    return frozenset(names)


def allows(tags: frozenset[str], kind: str | None, audience: str) -> bool:
    kinds = tags.intersection(KINDS)
    if kind is not None and kinds and kind not in kinds:
        return False
    if "owner" in tags and audience != "owner":
        return False
    return not ("trusted" in tags and audience == "unknown")


def select(text: str, kind: str | None = None, audience: str = "owner") -> str:
    """The blocks of `text` this reader gets doing this work, tag headings dropped.

    An ordinary heading left with nothing under it is dropped too, and a `## `
    inside fenced code is not a heading.
    """
    out: list[str] = []
    stack: list[tuple[int, frozenset[str] | None]] = []
    pending: list[tuple[int, str]] = []
    fenced = False

    def visible() -> bool:
        return all(t is None or allows(t, kind, audience) for _, t in stack)

    for line in text.splitlines():
        found = None
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            found = HEADING.match(line)
        if found:
            level = len(found.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            pending = [p for p in pending if p[0] < level]
            tags = tags_of(found.group(2))
            stack.append((level, tags))
            if tags is None and visible():
                pending.append((level, line))
            continue
        if not visible():
            continue
        if line.strip():
            for _, heading in pending:
                out += [heading, ""]
            pending = []
            out.append(line)
        elif not pending:
            out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")


def kind_of(value: object) -> str | None:
    """A caller's `kind` argument: one of KINDS, or None for the whole page."""
    kind = str(value or "").strip().lower()
    if not kind:
        return None
    if kind not in KINDS:
        raise ValueError(f"{kind!r} is not a kind of work; one of {list(KINDS)}")
    return kind
