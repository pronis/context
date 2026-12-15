"""The upstream's real context window, and where each number came from.

`tokens.py` already distinguishes a measured token count (`token_source = upstream`)
from a guess (`estimate`); every budget in `policy.py` is a share of the window, so the
same distinction has to exist for the window itself. llama-server exposes the loaded
model's real `n_ctx` on `GET /props` (`default_generation_settings.n_ctx`); ollama and
the cloud have no such endpoint, so those fall back to the configured value.
"""

from __future__ import annotations

import httpx

MEASURED = "measured"
CONFIGURED = "configured"


class WindowProbe:
    """Asks `/props` once and caches the answer for the life of the process.

    A 404 means this upstream has no `/props` at all (ollama) — it stops asking and
    keeps falling back to the configured window. Any other failure (upstream down,
    bad JSON) is not cached, so the next call tries again — the case a live session
    actually hit: the upstream comes back after a restart and is worth re-querying.

    `backend` is llama-server's own port, behind the socket that starts it: while it is
    stopped nothing is asked, since the question would be refused or would load the model.
    """

    def __init__(
        self, client: httpx.AsyncClient, upstream: str, configured: int, backend: str = ""
    ) -> None:
        self._client = client
        self._upstream = upstream
        self._configured = configured
        self._backend = backend
        self._resolved: tuple[int, str] | None = None
        self._absent = False

    async def window(self) -> tuple[int, str]:
        if self._resolved is not None:
            return self._resolved
        from context.guests import _asleep  # guests imports most of context: a cycle at import

        if not self._absent and not await _asleep(self._backend):
            measured = await self._probe()
            if measured is not None:
                self._resolved = (measured, MEASURED)
                return self._resolved
        return self._configured, CONFIGURED

    def known(self) -> tuple[int, str]:
        """The window as far as it is known without asking: `/props` is never called here,
        because asking it starts a llama-server that loads its model when needed."""
        return self._resolved or (self._configured, CONFIGURED)

    async def _probe(self) -> int | None:
        try:
            response = await self._client.get(f"{self._upstream}/props")
        except httpx.HTTPError:
            return None
        if response.status_code == 404:
            self._absent = True
            return None
        if response.status_code != 200:
            return None
        try:
            return int(response.json()["default_generation_settings"]["n_ctx"])
        except (ValueError, KeyError, TypeError):
            return None


__all__ = ["CONFIGURED", "MEASURED", "WindowProbe"]
