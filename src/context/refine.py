"""Condensation of an evicted span, layered onto the scroll (scroll.py) as an optional extra.

The scroll's hard invariant is unchanged by anything here: `ScrollStore._cut_span` never
rewrites or drops a verbatim turn row, and `span_turns`/`restore_compaction` still give the
evicted bytes back exactly. A `Refiner` only supplies the *headline* text a span carries in
the live window in place of `headline_for`'s mechanical, verbatim-or-arithmetic line — a
shorter, model-written condensation a reader can skim instead. Off by default: `ScrollStore`
with no refiner configured produces byte-identical headlines to today.

The same seam also refines an OUTGOING prompt before it leaves the box — squeezing the live
window itself rather than only what falls off it (a "double shot"). That is built in app.py's
`refine_outgoing_prompt`, called from `proxy()`: refining what the model actually reads changes
caller intent, which eviction-headline condensation does not, so it has its own opt-in
(`config.doubleshot_when`, off by default) distinct from this module's. Because it is a cloud
call like any escalation, `refine_outgoing_prompt` puts it through the same egress fence —
provenance filter, redaction, spend cap, one ledger row per attempt — rather than a second
copy of that accounting.
"""

from __future__ import annotations

import sqlite3
from typing import Protocol

import httpx

from context.cloud import CloudConfig
from context.name import NAME


class Refiner(Protocol):
    def refine(self, rows: list[sqlite3.Row]) -> str:
        """A short natural-language condensation of an evicted span's turns.

        `rows` are the verbatim turn rows being cut, in seq order — this reads them, it
        never mutates or removes them; the result only becomes the span's stored `headline`.
        """
        ...


class StubRefiner:
    """Deterministic and offline. Tests pin expectations on this, never on a real model."""

    def refine(self, rows: list[sqlite3.Row]) -> str:
        tokens = sum(row["tokens"] for row in rows)
        gist = "; ".join(" ".join(row["content"].split())[:40] for row in rows)
        return f"[condensed] {len(rows)} turns, {tokens} tokens: {gist}"


class CloudRefiner:
    """Calls cloud.py's pinned cheap/long-context OpenRouter route to condense a span.

    UNEXERCISED: wired for shape only. Nothing in this repo's tests or default config
    constructs one with a real API key, and none of the test doubles simulate a response —
    the sandbox this was built in has no OpenRouter key and no outbound network to it. The
    first live call through this path, and the correctness check that goes with it, is
    the owner's to make.
    """

    def __init__(
        self,
        config: CloudConfig,
        purpose: str = "cheap",
        client: httpx.Client | None = None,
    ) -> None:
        # Same rule as CloudUpstream (cloud.py): privacy mode refuses to construct, never
        # merely to call, so a private box fails at boot rather than at the first refine.
        config.privacy.refuse(
            config.service, "the outgoing-prompt double shot (PRONIS_DOUBLESHOT_WHEN)"
        )
        self._config = config
        self.purpose = purpose
        self._client = client or httpx.Client()

    def refine(self, rows: list[sqlite3.Row]) -> str:
        route = self._config.route_for(self.purpose)
        if route is None:
            raise RuntimeError(f"no cloud route configured for purpose {self.purpose!r}")
        transcript = "\n".join(f"{row['role']}: {row['content']}" for row in rows)
        response = self._client.post(
            f"{self._config.base_url}/chat/completions",
            headers={
                "authorization": f"Bearer {self._config.api_key}",
                "content-type": "application/json",
                # Mirrors CloudUpstream.headers (cloud.py) — OpenRouter attributes calls
                # to the app that made them; ours is local-only.
                "x-title": NAME,
            },
            json={
                "model": route.model,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Condense the following conversation turns into one short"
                            " paragraph a later reader can skim in place of the verbatim"
                            f" text:\n\n{transcript}"
                        ),
                    }
                ],
            },
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"]).strip()


__all__ = ["CloudRefiner", "Refiner", "StubRefiner"]
