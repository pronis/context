"""A chat answer's connection goes back to the shared client's pool however its reader leaves.

Over real sockets only: an in-process fake transport has no pool, and every Stop test that used
one passed while the cut leaked. `cut_off` once cut its read with `Task.cancel()` and then
waited in a `gather` the leaving reader cancelled too, which cancelled the read a second time,
inside httpcore's shielded close: each reader that left early kept one connection
checked out, and after the 2026-11-19 00:44 restart 100 streamed Tiiny answers filled the pool
by 01:24, so every model call through hai-context waited forever.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from pronis_context.app import create_app
from pronis_context.auth import GATEWAY, SURFACE
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
SURFACE_TOKEN = "surface-only-secret"
FIRST = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'


class KeepAliveModel:
    """A model server as nginx fronts the Tiiny: HTTP/1.1 keep-alive, the stream chunked.
    The answer's second chunk waits for `go`; everything but a chat is a 404."""

    def __init__(self) -> None:
        self.go = asyncio.Event()
        self.chats = 0

    async def serve(self, reader, writer) -> None:
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode()
                length = next((int(line.split(":")[1]) for line in head.split("\r\n")
                               if line.lower().startswith("content-length")), 0)  # fmt: skip
                body = await reader.readexactly(length) if length else b""
                if head.split()[1] != CHAT:
                    writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
                                 b"Content-Length: 2\r\nConnection: keep-alive\r\n\r\n{}")
                    await writer.drain()
                    continue
                assert json.loads(body)["stream"] is True
                self.chats += 1
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                             b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n")
                for piece in (FIRST, b"data: [DONE]\n\n"):
                    writer.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                    await writer.drain()
                    await self.go.wait()
                writer.write(b"0\r\n\r\n")
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()


async def drive(app, leave: str, gone: asyncio.Event, model: str = "whatever",
                headers: dict[str, str] | None = None) -> None:
    """One streamed chat as uvicorn hands it to the app (ASGI 2.3, so Starlette listens for
    the disconnect), the reader leaving `before-start`, `after-first-chunk`, `after-end` (once
    the last body message came, as a client does that read the whole answer) or when `gone`.
    `headers` replace the owner's token, for the guest door."""
    first, end = asyncio.Event(), asyncio.Event()
    delivered = False

    async def receive() -> dict:
        nonlocal delivered
        if not delivered:
            delivered = True
            body = {"model": model, "stream": True,
                    "messages": [{"role": "user", "content": "hello"}]}  # fmt: skip
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        if leave == "after-first-chunk":
            await first.wait()
        elif leave == "after-end":
            await end.wait()
        elif leave != "before-start":
            await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.body":
            if message.get("body"):
                first.set()
            if not message.get("more_body", False):
                end.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": CHAT,
        "raw_path": CHAT.encode(), "query_string": b"", "root_path": "",
        "headers": [*((k.encode(), v.encode()) for k, v in
                      (headers or {"authorization": f"Bearer {TOKEN}"}).items()),
                    (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 18701),
    }  # fmt: skip
    await asyncio.wait_for(app(scope, receive, send), 5)


@pytest.mark.parametrize("leave", ["before-start", "after-first-chunk", "stop"])
async def test_a_chat_reader_leaving_early_hands_its_connection_back(config, leave):
    model = KeepAliveModel()
    server = await asyncio.start_server(model.serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    transport = httpx.AsyncHTTPTransport()
    both = replace(config, upstream=f"http://127.0.0.1:{port}",
                   tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN})  # fmt: skip
    app = create_app(both, httpx.AsyncClient(transport=transport))
    gone = asyncio.Event()
    try:
        async with app.router.lifespan_context(app):
            for _ in range(3):
                chat = asyncio.ensure_future(drive(app, leave, gone))
                if leave == "stop":
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                                 base_url="http://ctx") as cockpit:  # fmt: skip
                        for _ in range(200):
                            stop = await cockpit.post("/v1/chat/stop", headers={
                                "authorization": f"Bearer {SURFACE_TOKEN}"})
                            if stop.json()["stopped"]:
                                break
                            await asyncio.sleep(0.01)
                        else:
                            raise AssertionError("the chat was never held")
                    gone.set()
                await chat
                gone.clear()
            await asyncio.sleep(0.2)  # a close handed to a task gets its turn
            held = [repr(c) for c in transport._pool.connections if "ACTIVE" in repr(c)]
    finally:
        model.go.set()
        server.close()
    # A reader gone before its turn is never sent: a generation then runs for nobody.
    expected = 0 if leave == "before-start" else 3
    assert model.chats == expected, "the model was not asked once per chat"
    assert held == []
