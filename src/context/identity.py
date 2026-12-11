"""Who the model is, for a lane that has no agent loop to tell it.

A fifth outbound rewrite beside `compose_concepts`, `compact_instructions`,
`compact_tools` and the double shot, at the same `app.py` call site — and the
one that fixes an absence rather than trimming an excess.

The engine's `SystemPromptBuilder` is what normally puts SOUL.md in front of a
model, so every caller that reaches a model *without* going through the agent
loop runs with no constitution at all. That is not an edge: it is the coding
judge (`background/plugin.py` sends a lone user message), the research
synthesiser (`research/synth.py` sends its own local system prompt) and the
cloud escalation lane (no agent loop by construction). The judge grading an
unattended coding run is about as decision-facing as this box gets, and it has
been doing it with none of the owner's rules in front of it.

A caller names the audience it is speaking for with `x-pronis-audience` and the
kind of work it is doing with `x-pronis-kind` (D.84), and the composed persona for
that pair (`machine/alignment/compose.py`, written to
the engine's own `personas/<audience>/<kind>/` directory) is prepended as a marked
`identity` block. Marked, because `policy.section_of` then pins it in the window
and `instructions.compact_instructions` renders it at the tier the serving model
resolves to — so "which sections" and "how much detail" compose without either
knowing about the other.

**The header is a claim, not a credential.** A request with no recognised token
is composed for `unknown` whatever it asked for, which is SOUL's own rule — the
tier is fixed at ingest by the security layer, never by what the message says.
The audience name is also the only thing that reaches the filesystem path, so it
is checked against the allowlist before it is joined, never after.
"""

from __future__ import annotations

from pathlib import Path

from context import pronis

IDENTITY = "identity"
AUDIENCE_HEADER = "x-pronis-audience"
KIND_HEADER = "x-pronis-kind"

#: `machine/alignment/compose.py`'s own lists: the fork's
#: `security.trust.TrustTier`, and the kinds of work a lane declares (D.84).
#: Restated rather than imported: sidecars integrate over the wire, not over
#: cross-repo imports.
AUDIENCES = ("owner", "trusted", "unknown")
KINDS = ("code", "research", "reasoning", "human", "memory")
#: What a caller with no recognised token is composed for, whatever it claimed.
UNAUTHENTICATED = "unknown"


def personas_root() -> Path:
    return Path(pronis.env("PRONIS_PERSONAS_ROOT") or Path.home() / ".openjarvis" / "personas")


def resolve_audience(claimed: str | None, principal: str | None) -> str | None:
    """The audience this request is actually composed for.

    None means "no identity asked for" — the engine's own agent loop already
    carries its persona from the builder, so injection is opt-in by header and a
    caller that sends none keeps today's behaviour exactly.
    """
    claimed = (claimed or "").strip().lower()
    if not claimed:
        return None
    if principal is None:
        return UNAUTHENTICATED
    return claimed if claimed in AUDIENCES else UNAUTHENTICATED


def identity_text(audience: str, root: Path | None = None, kind: str | None = None) -> str:
    """The composed constitution for one audience, or "" when there is none.

    The allowlist check is the containment check: an audience name is a single
    path segment from the fixed tuple, so nothing a caller sends can traverse
    out of the personas directory.
    """
    if audience not in AUDIENCES:
        return ""
    # A kind outside the list is the agent loop's whole persona, never a path.
    folder = (root or personas_root()) / audience
    target = (folder / kind if kind in KINDS else folder) / "SOUL.md"
    try:
        return target.read_text(encoding="utf-8").strip()
    except OSError:
        # A box whose personas were never composed answers exactly as it does
        # today. A missing constitution must not fail the request it was meant
        # to govern; `write_personas()` not having run is an install problem.
        return ""


def inject_identity(
    messages: list[dict] | None,
    audience: str | None,
    root: Path | None = None,
    kind: str | None = None,
) -> list[dict] | None:
    """`messages` with the audience's constitution in front, marked `identity`.

    Returns the list unchanged (the same object, so the caller's `is not` check
    works) when there is no audience, nothing composed for it, or the caller
    already carries an identity block of its own — the agent loop's persona is
    not replaced or doubled by this.
    """
    if not messages or not audience:
        return messages
    if any(isinstance(m, dict) and m.get("name") == IDENTITY for m in messages):
        return messages
    text = identity_text(audience, root, kind)
    if not text:
        return messages
    return [{"role": "system", "name": IDENTITY, "content": text}, *messages]


__all__ = [
    "AUDIENCES",
    "AUDIENCE_HEADER",
    "KINDS",
    "KIND_HEADER",
    "IDENTITY",
    "identity_text",
    "inject_identity",
    "personas_root",
    "resolve_audience",
]
