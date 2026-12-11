"""The `composite` backend: one `MemoryRegistry` key over the three tiers.

Every engine instantiation site reads one config value,
`config.memory.default_backend`, so exactly one backend is ever built
(`cli/ask.py`, `cli/serve.py`, `system/builder.py`, `cli/memory_cmd.py`,
`sdk.py`). While it says `sqlite`, the `anneal` and `memoryfield` keys this
package registers are reachable only by name and nothing in the engine asks
for them by name — registered, never constructed. Setting it to `composite` (or `hai`, its
name until the rename) builds this instead, which composes the three already-registered
backends rather than adding a fourth store.

**store() routes, it never fans out.** `metadata["tier"]` wins if a caller
sets one; otherwise `metadata["episode_type"]` means anneal and
`metadata["provenance"]` means memoryfield (each tier's own kwarg, so the
caller that knows the tier is already saying so), and everything else goes to
sqlite, the document-chunk tier the ABC describes. Writing one content to
three stores was rejected: `hai-os/DECISIONS.md` D.10 — anneal is not a
monitoring sink, and a tier holding every agent scratch write makes `recall` a
log search. The returned id is `<tier>:<tier's own id>` so `delete` can find it
again.

**retrieve() interleaves by rank, it does not sort by score.** The tiers'
scores are not comparable — anneal's is `1/(rank+1)` of its relevance order, not a
similarity, memoryfield's is a real cosine, sqlite's is its own — so sorting
them together would let one tier's scale decide the whole list, and the score
floor downstream (`tools/storage/context.py`, `r.score >= cfg.min_score`)
would then cut by scale rather than by relevance. Each tier is asked for
`top_k`, its own ranking is kept, and the merged list takes rank 0 of every
tier, then rank 1, and so on. The score handed downstream is the composite
position, `1/(position+1)`, which is the one quantity every tier's answer
shares; the tier's own score survives in `metadata["tier_score"]`.

**A sqlite hit must share words with the question.** That tier ORs the question's
words, so one shared word is a hit. Its bm25 cannot carry a floor: on the same
questions it ran from 1e-6 on one row to 30 on 180 (measured 2026-11-05, 70
recorded questions over memoryfield paragraphs).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from context import pronis

log = logging.getLogger(__name__)

#: Tier order — both the construction order and the interleave order at equal
#: rank. memoryfield first because its rank 0 is a real semantic match.
TIERS = ("memoryfield", "docs", "anneal", "sqlite")

#: Keyword tiers whose hits must share words with the question: both OR the
#: question's words. `docs` is registered by hai-os (`machine/system/docs.py`):
#: the pages a person reads, so a question about the system meets them first.
WORD_FLOOR = frozenset({"sqlite", "docs"})

#: Where a write with no tier hint goes: the document-chunk store, which is
#: what the `MemoryBackend` ABC describes and the only tier that can delete.
DEFAULT_TIER = "sqlite"

#: The fewest real words a sqlite hit must share with the question, overridable
#: with `PRONIS_SQLITE_MIN_WORDS`. On 13 short recorded questions over 180 paragraphs,
#: top-5 hits fell from 60 to 6; a floor of half the question's words as well
#: left 1, too few to tell it was better.
MIN_WORDS = 2

#: Words any note contains, so sharing one says nothing about the question.
_STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from has have how i if in is it its me"
    " my no not of on or our so that the their them then there these they this to us was"
    " we were what when where which who why will with would you your".split()
)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in _STOPWORDS}


def shares_enough(query: str, content: str) -> bool:
    """A question with fewer real words than the floor needs them all; "what is this?"
    has none, so it reaches nothing."""
    asked = _words(query)
    floor = int(pronis.env("PRONIS_SQLITE_MIN_WORDS", MIN_WORDS))
    return bool(asked) and len(asked & _words(content)) >= min(floor, len(asked))


def route(metadata: dict[str, Any]) -> str:
    """The store() routing rule. Consumes `metadata["tier"]` when present."""
    tier = metadata.pop("tier", None)
    if tier is not None:
        if tier not in TIERS:
            raise ValueError(f"metadata['tier'] {tier!r} is not one of {TIERS}")
        return str(tier)
    if "episode_type" in metadata:
        return "anneal"
    if "provenance" in metadata:
        return "memoryfield"
    return DEFAULT_TIER


def open_tiers(**kwargs: Any) -> dict[str, Any]:
    """Build every registered tier, in `TIERS` order, skipping what fails.

    `db_path` is forwarded to sqlite only — it is what `cli/serve.py` and
    `system/builder.py` pass to `MemoryRegistry.create` whatever the key is.
    """
    from openjarvis.core.registry import MemoryRegistry

    db_path = kwargs.pop("db_path", None)
    tiers: dict[str, Any] = {}
    for name in TIERS:
        if not MemoryRegistry.contains(name):
            continue
        try:
            if name == "sqlite" and db_path:
                tiers[name] = MemoryRegistry.create(name, db_path=db_path, **kwargs)
            else:
                tiers[name] = MemoryRegistry.create(name, **kwargs)
        except Exception:
            log.warning("memory tier %r could not be built; the composite runs without it",
                        name, exc_info=True)
    return tiers


def build_backend_class() -> type:
    """Build `HaiMemoryBackend`, importing OpenJarvis's ABC lazily."""
    from openjarvis.tools.storage._stubs import MemoryBackend, RetrievalResult

    class HaiMemoryBackend(MemoryBackend):
        """One backend over anneal, memoryfield and sqlite. See the module docstring."""

        backend_id = "composite"

        def __init__(self, tiers: dict[str, Any]) -> None:
            self.tiers = tiers

        def store(
            self,
            content: str,
            *,
            source: str = "",
            metadata: dict[str, Any] | None = None,
        ) -> str:
            metadata = dict(metadata or {})
            tier = route(metadata)
            backend = self.tiers.get(tier)
            if backend is None:
                raise RuntimeError(
                    f"memory tier {tier!r} is not available; a write is refused rather "
                    f"than diverted to another tier (available: {sorted(self.tiers)})"
                )
            return f"{tier}:{backend.store(content, source=source, metadata=metadata)}"

        def retrieve(
            self,
            query: str,
            *,
            top_k: int = 5,
            **kwargs: Any,
        ) -> list[RetrievalResult]:
            ranked: list[tuple[str, list[Any]]] = []
            for name, backend in self.tiers.items():
                try:
                    hits = list(backend.retrieve(query, top_k=top_k, **kwargs))[:top_k]
                    if name in WORD_FLOOR:
                        hits = [h for h in hits if shares_enough(query, h.content)]
                except Exception:
                    # A dead anneal subprocess degrades the answer; it never
                    # takes out the turn.
                    log.warning("memory tier %r failed to answer; skipping it",
                                name, exc_info=True)
                    continue
                if hits:
                    ranked.append((name, hits))

            merged: list[tuple[str, int, Any]] = []
            for rank in range(top_k):
                for name, hits in ranked:
                    if rank < len(hits):
                        merged.append((name, rank, hits[rank]))

            out = []
            for position, (name, rank, hit) in enumerate(merged[:top_k]):
                metadata = dict(getattr(hit, "metadata", None) or {})
                metadata |= {"tier": name, "tier_rank": rank, "tier_score": hit.score}
                out.append(
                    RetrievalResult(
                        content=hit.content,
                        score=1.0 / (position + 1),
                        source=hit.source or name,
                        metadata=metadata,
                    )
                )
            return out

        def delete(self, doc_id: str) -> bool:
            """Delete by the `<tier>:<id>` this backend's `store` returned.

            An id minted elsewhere is offered to the tiers that can delete. An
            anneal id routes to anneal, which raises: the composite reports the
            tier's refusal rather than returning a `False` that reads as
            "no such document".
            """
            tier, _, native = doc_id.partition(":")
            if native and tier in self.tiers:
                return self.tiers[tier].delete(native)
            for name in TIERS:
                backend = self.tiers.get(name)
                if backend is None:
                    continue
                try:
                    if backend.delete(doc_id):
                        return True
                except NotImplementedError:
                    continue
            return False

        def count(self) -> int:
            """Documents across every tier that can be counted.

            `/v1/memory/stats` calls this and turns an exception into a 500, so a
            tier that cannot count (anneal has no such call, and a tier can be
            absent entirely) contributes nothing rather than taking the endpoint
            down. That makes this a floor, not a census — which is the honest
            reading anyway, since the tiers do not share a notion of "document".
            """
            total = 0
            for name in TIERS:
                backend = self.tiers.get(name)
                counter = getattr(backend, "count", None)
                if counter is None:
                    continue
                try:
                    total += int(counter())
                except Exception:
                    log.debug("memory tier %r could not be counted", name, exc_info=True)
            return total

        def close(self) -> None:
            """Close every tier that can be closed. Never raises: a shutdown path."""
            for name in TIERS:
                closer = getattr(self.tiers.get(name), "close", None)
                if closer is None:
                    continue
                try:
                    closer()
                except Exception:
                    log.warning("memory tier %r did not close cleanly", name, exc_info=True)

        def clear(self) -> None:
            raise NotImplementedError(
                "the hai composite is never cleared: only its sqlite tier can be wiped, "
                "and wiping that alone would report a clear anneal and memoryfield "
                "refused. Clear a tier through its own MemoryRegistry key."
            )

    return HaiMemoryBackend


#: The registry keys, plain first. `hai` is what every box's `[memory] default_backend` holds until
#: its setup run rewrites it (plan F4b); it goes at R7.
KEYS = ("composite", "hai")


def register() -> None:
    """Register the composite under each of `KEYS`. Idempotent.

    The tiers are resolved when the backend is created, not here, so this may
    run before or after the tiers register themselves.
    """
    from openjarvis.core.registry import MemoryRegistry

    backend_cls = build_backend_class()
    for key in KEYS:
        if not MemoryRegistry.contains(key):
            MemoryRegistry.register_value(key, lambda **kwargs: backend_cls(open_tiers(**kwargs)))


__all__ = [
    "KEYS", "TIERS", "DEFAULT_TIER", "route", "open_tiers", "build_backend_class", "register",
]
