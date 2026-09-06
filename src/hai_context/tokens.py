"""Token counts, and where each one came from.

The upstream's own tokenizer is the only count that matches the window it enforces;
chars/4 is a fallback estimate. Which of the two produced a number is recorded with the
turn, so an estimate is never later read as a measurement.
"""

from __future__ import annotations

import httpx

UPSTREAM = "upstream"
ESTIMATE = "estimate"


def estimate(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class TokenCounter:
    """Asks `POST {upstream}/tokenize`.

    A 404 means this upstream has no tokenizer at all (ollama) — it stops asking and
    keeps falling back to the estimate. Any other failure (upstream down, bad JSON) is
    not cached, so the next call tries again — the momentary hiccup a live session
    actually hit should not mislabel every turn afterward as an estimate.
    """

    def __init__(self, client: httpx.AsyncClient, upstream: str) -> None:
        self._client = client
        self._upstream = upstream
        self.available: bool | None = None
        self._absent = False

    async def count(self, text: str) -> tuple[int, str]:
        if not self._absent:
            tokens = await self._upstream_count(text)
            if tokens is not None:
                self.available = True
                return tokens, UPSTREAM
        self.available = False
        return estimate(text), ESTIMATE

    async def _upstream_count(self, text: str) -> int | None:
        try:
            response = await self._client.post(
                f"{self._upstream}/tokenize", json={"content": text}
            )
        except httpx.HTTPError:
            return None
        if response.status_code == 404:
            self._absent = True
            return None
        if response.status_code != 200:
            return None
        try:
            tokens = response.json().get("tokens")
        except ValueError:
            return None
        return len(tokens) if isinstance(tokens, list) else None
