# ruff: noqa: F811  (the imported fixtures are used by name below)
"""A streamed reply waits for the disk a fixed number of times, however long it is. The gate keeps
the tests' files in memory, so a slow write no longer shows as a slow test: the waits are counted
instead, which gives the same answer on every machine."""

from __future__ import annotations

import os
import sqlite3
from functools import partial

import httpx
import pytest

from tests.conftest import TOKEN
from tests.test_cloud_passthrough import BODY, coded
from tests.test_guest_door import (  # noqa: F401  (fixtures)
    CHAT,
    LOGIN,
    ModelServer,
    chat,
    door,
    model,
    owner_app,
    sharing,
    talk,
)
from tests.test_proxy import PAYLOAD

SHORT, LONG = 3, 60
FRAME = b'data: {"choices":[{"delta":{"content":"word "}}]}\n\n'
END = [b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"cost":0.001}}\n\n',
       b"data: [DONE]\n\n"]  # fmt: skip


@pytest.fixture
def waits(monkeypatch) -> list[str]:
    """Every commit and fsync from here on, on every database opened after this fixture. A write
    outside a transaction commits by itself, with no COMMIT to see, so it counts as one."""
    seen: list[str] = []

    def traced(db: sqlite3.Connection, statement: str) -> None:
        verb = statement.split(maxsplit=1)[0].upper().rstrip(";")
        alone = verb in ("INSERT", "UPDATE", "DELETE", "REPLACE") and not db.in_transaction
        if alone or verb in ("COMMIT", "END"):
            seen.append(statement)

    real_connect, real_fsync = sqlite3.connect, os.fsync

    def connect(*args, **kwargs):
        db = real_connect(*args, **kwargs)
        db.set_trace_callback(partial(traced, db))
        return db

    def fsync(fd):
        seen.append("fsync")
        return real_fsync(fd)

    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(os, "fsync", fsync)
    return seen


async def counted(waits, ask) -> tuple[int, int]:
    """The waits of a short and of a long reply, once a first one has made the chat's own rows."""
    found = []
    for words in (1, SHORT, LONG):
        waits.clear()
        reply = await ask([FRAME] * words + END)
        assert (reply.status_code, reply.content.count(b"word")) == (200, words), reply.text
        found.append(len(waits))
    return found[1], found[2]


async def test_a_local_chat_waits_for_the_disk_three_times_at_any_length(waits, client, upstream):
    async def ask(chunks):
        upstream.chunks = chunks
        return await client.post(CHAT, json=PAYLOAD, headers={"x-pronis-token": TOKEN})

    assert await counted(waits, ask) == (3, 3)


async def test_a_cloud_chat_waits_for_the_disk_five_times_at_any_length(waits, client, upstream):
    async def ask(chunks):
        upstream.cloud_stream = chunks
        return await coded(client, {**BODY, "stream": True})

    assert await counted(waits, ask) == (5, 5)


async def test_a_guests_chat_waits_for_the_disk_once_at_any_length(
    waits, sharing, door, model, monkeypatch
):
    plain = ModelServer.handle_async_request
    chunks: list[bytes] = []

    async def body():
        for chunk in chunks:
            yield chunk

    async def streams(self, request):
        answer = await plain(self, request)
        if request.url.path != CHAT:
            return answer
        return httpx.Response(200, headers=answer.headers, content=body())

    monkeypatch.setattr(ModelServer, "handle_async_request", streams)

    async def ask(wanted):
        chunks[:] = wanted
        async with talk(door) as c:
            return await c.post(CHAT, headers=LOGIN, json=chat())

    assert await counted(waits, ask) == (1, 1)
