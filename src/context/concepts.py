"""Concept composition: a fourth outbound rewrite alongside `compact_tools`,
`compact_instructions` and the double shot, at the same app.py call site.

`instructions.py` (T2) answers "how much detail" for a block the caller already put
in the request. This module answers the question T2 explicitly leaves out of scope:
whether a concept that is NOT yet resident should be added at all. Nothing in an
instruction block is a machine-readable "I need this now" event the way a tool call
is (`toolschemas.py`'s docstring), so this has to run on evidence instead of a model
judging it (rejected: the only in-proxy refiner is `refine.py`'s `CloudRefiner`,
cloud-only and UNEXERCISED, against the local-first requirement).

Three independent sources of evidence can name a concept, and they compose — a
concept loads if any ENABLED source names it, each source behind its own flag
defaulting off (do NOT build one fused mechanism; do NOT pick one strategy):

1. CALLER declares it — hai-research's dispatcher already decides which single
   skill a task needs; that seam is its own task. Not built here.
2. LEXICAL match of the incoming task text against concept names — verdict.py's
   own shape for skill matching: cheap, no model, blind to a concept the caller
   did not name. Built here, as `lexical_source`.
3. The senses-bus `triggers:` frontmatter field, parsed by hai-research's
   `skills.py` and executed by no lane today. Not built here.

`SOURCES` is the registration point: source 1 and 3 add an entry each, elsewhere,
without touching `compose_concepts`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from pronis_context.scroll import message_text

LEXICAL = "lexical"

# A source reads the request and the catalog and names the concepts it thinks this
# request needs, from observables only — never a model (verdict.py's own rule: a
# model's confidence rides along as an annotation, never a branch).
Source = Callable[[list[dict], dict[str, str]], set[str]]


@dataclass(frozen=True)
class ConceptDecision:
    # Every enabled source that named this concept, sorted — so two sources agreeing
    # is visible as two names, not a second copy of the concept.
    sources: tuple[str, ...]


def lexical_source(messages: list[dict], catalog: dict[str, str]) -> set[str]:
    """Concept names the latest user turn plainly names, by the same case-insensitive
    substring match `toolschemas._mentioned_skills` uses for skills — good enough to
    let a first call through without waiting for a use event that instructions have
    no equivalent of, and blind in the same direction: a concept the user did not
    name by its exact catalog key is never matched."""
    latest_user = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None
    )
    if latest_user is None:
        return set()
    text = message_text(latest_user).lower()
    return {name for name in catalog if name and name.lower() in text}


SOURCES: dict[str, Source] = {LEXICAL: lexical_source}


def compose_concepts(
    messages: list[dict] | None,
    catalog: dict[str, str],
    sources: dict[str, Source],
) -> tuple[list[dict], dict[str, ConceptDecision]]:
    """New concept messages to append this turn, and which enabled source named each
    one. Empty decisions means every enabled source looked and found nothing — the
    silent failure this exists to make loud: a concept that should have loaded did
    not, and nothing else in the stack would have said so."""
    if not messages or not catalog or not sources:
        return [], {}
    resident = {
        message["name"][len("concept:") :]
        for message in messages
        if isinstance(message, dict)
        and isinstance(message.get("name"), str)
        and message["name"].startswith("concept:")
    }
    votes: dict[str, set[str]] = {}
    for source_name, source in sources.items():
        for concept in source(messages, catalog):
            if concept in catalog and concept not in resident:
                votes.setdefault(concept, set()).add(source_name)
    decisions = {name: ConceptDecision(tuple(sorted(votes[name]))) for name in sorted(votes)}
    added = [
        {"role": "system", "name": f"concept:{name}", "content": catalog[name]}
        for name in decisions
    ]
    return added, decisions


def summarize(decisions: dict[str, ConceptDecision]) -> str:
    """The turn-record idiom `token_source = estimate` follows: a plain string tag
    that distinguishes a real answer from a guess. `"none"` means composition ran
    and every enabled source found nothing for this request — worth noticing, unlike
    composition never having run at all (that call site passes no summary)."""
    if not decisions:
        return "none"
    return json.dumps({name: list(decision.sources) for name, decision in decisions.items()})


__all__ = [
    "LEXICAL",
    "SOURCES",
    "ConceptDecision",
    "Source",
    "compose_concepts",
    "lexical_source",
    "summarize",
]
