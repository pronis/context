"""A stop must not wait on a stream that never ends.

The cockpit's backend holds `/v1/chat/reasoning` open forever, and uvicorn's default stop waits
for every open request: each restart of hai-context sat 90 s until systemd killed it, and a
cockpit reloading in that gap lost its box models (2026-11-08)."""

from __future__ import annotations

import asyncio
import socket
import time

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route

from hai_context.__main__ import GRACE_S, door_config, owner_config


async def _forever(_request):
    async def lines():
        # Like `sse_of`: one event, then a wait on a queue nothing writes to. Only a send
        # notices a closed connection, so an idle stream never ends by itself.
        yield b"data: {}\n\n"
        await asyncio.Event().wait()

    return StreamingResponse(lines(), media_type="text/event-stream")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _stop_seconds(config: uvicorn.Config) -> float:
    server = uvicorn.Server(config)
    task = asyncio.ensure_future(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("GET", f"http://127.0.0.1:{config.port}/forever") as response:
            assert response.status_code == 200
            # Read the first event and keep the iterator: a `break` out of it closes the stream,
            # and the cockpit's backend never lets go.
            chunks = response.aiter_bytes()
            await chunks.__anext__()
            started = time.monotonic()
            server.should_exit = True
            await asyncio.wait_for(task, GRACE_S + 10)
            return time.monotonic() - started


def test_both_servers_stop_while_a_stream_is_open():
    app = Starlette(routes=[Route("/forever", _forever)])
    for config in (owner_config(app, "127.0.0.1", _free_port()), door_config(app, _free_port())):
        took = asyncio.run(_stop_seconds(config))
        assert took < GRACE_S + 2, f"stopping took {took:.1f}s with a stream open"
