"""llama.cpp KV-slot control: POST /slots/{id}?action=save|restore around the
proxy's own compaction, so undoing a compaction does not replay the prompt.

Nothing on the OpenAI-compatible wire says which llama-server slot served a
request, so the mapping here (hash of the session key) is correct only when the
server runs a single slot (`-np 1` — the composition's one-owner, one-active-session
premise): every session then lands on slot 0. A multi-slot deployment needs a
caller that pins `id_slot` per request; not wired here.
"""

from __future__ import annotations

import hashlib

import httpx

DEFAULT_N_PARALLEL = 1


def slot_id_for(session_key: str, n_parallel: int = DEFAULT_N_PARALLEL) -> int:
    if n_parallel <= 1:
        return 0
    digest = hashlib.sha256(session_key.encode()).digest()
    return int.from_bytes(digest[:4], "big") % n_parallel


def slot_filename(session_key: str, compaction_id: int) -> str:
    """A name safe as a bare filename — llama-server writes it under its own
    `--slot-save-path`, one file per (session, compaction)."""
    short = hashlib.sha256(session_key.encode()).hexdigest()[:16]
    return f"{short}-{compaction_id}.bin"


class SlotClient:
    """A save/restore failure never blocks the proxy's own request path — the KV
    cache is a speed optimization, not the source of truth (the scroll's SQLite
    rows are)."""

    def __init__(
        self, client: httpx.AsyncClient, upstream: str, n_parallel: int = DEFAULT_N_PARALLEL
    ) -> None:
        self._client = client
        self._upstream = upstream
        self.n_parallel = n_parallel

    async def save(self, session_key: str, filename: str) -> bool:
        return await self._action(session_key, "save", filename)

    async def restore(self, session_key: str, filename: str) -> bool:
        return await self._action(session_key, "restore", filename)

    async def _action(self, session_key: str, action: str, filename: str) -> bool:
        slot_id = slot_id_for(session_key, self.n_parallel)
        try:
            response = await self._client.post(
                f"{self._upstream}/slots/{slot_id}",
                params={"action": action},
                json={"filename": filename},
            )
        except httpx.HTTPError:
            return False
        return response.status_code == 200


__all__ = ["SlotClient", "slot_id_for", "slot_filename"]
