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

from pronis_context.__main__ import GRACE_S, door_config, owner_config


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


async def _slow(_request):
    async def lines():
        for n in range(4):
            yield f"data: {n}\n\n".encode()
            await asyncio.sleep(0.5)

    return StreamingResponse(lines(), media_type="text/event-stream")


async def _stop_mid_stream(path: str, drain_s: float):
    """Open `path` on a door, stop the door after its first chunk; return (body, stop seconds)."""
    app = Starlette(routes=[Route("/slow", _slow), Route("/forever", _forever)])
    config = door_config(app, _free_port(), drain_s)
    server = uvicorn.Server(config)
    task = asyncio.ensure_future(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    body = b""
    async with httpx.AsyncClient(timeout=None) as client:
        try:
            async with client.stream("GET", f"http://127.0.0.1:{config.port}{path}") as response:
                chunks = response.aiter_bytes()
                body = await chunks.__anext__()
                started = time.monotonic()
                server.should_exit = True
                try:
                    async for chunk in chunks:
                        body += chunk
                except httpx.HTTPError:
                    pass
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 15)
    return body, time.monotonic() - started


def test_a_door_stop_lets_a_chat_in_flight_finish_within_the_drain(monkeypatch):
    # The stream outlives GRACE_S (patched down to 1 s) but not the 5 s drain.
    monkeypatch.setattr("pronis_context.__main__.GRACE_S", 1)
    body, took = asyncio.run(_stop_mid_stream("/slow", 5))
    assert body.count(b"data: ") == 4, body
    assert took < 4


def test_a_door_stop_cuts_a_request_past_the_drain(monkeypatch):
    monkeypatch.setattr("pronis_context.__main__.GRACE_S", 4)
    body, took = asyncio.run(_stop_mid_stream("/forever", 1))
    assert body.count(b"data: ") == 1
    assert 0.8 < took < 3, f"cut after {took:.1f}s, the drain is 1 s"


def test_an_idle_door_stops_at_once():
    async def idle() -> float:
        server = uvicorn.Server(door_config(Starlette(), _free_port(), 60))
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.02)
        started = time.monotonic()
        server.should_exit = True
        await asyncio.wait_for(task, 5)
        return time.monotonic() - started

    assert asyncio.run(idle()) < 1


def test_sigterm_lets_a_door_chat_finish_before_the_model_client_closes(monkeypatch):
    """The real stop: SIGTERM to the process. uvicorn re-raised it once the owner's server
    ended (killing the door mid-drain), and the owner's lifespan closed the shared model
    client after GRACE_S, under a guest chat still streaming through it."""
    import os
    import signal
    from contextlib import asynccontextmanager

    from pronis_context.__main__ import _QuietServer, run_both

    monkeypatch.setattr("pronis_context.__main__.GRACE_S", 1)
    closed: list[float] = []

    @asynccontextmanager
    async def lifespan(_app):
        yield
        closed.append(time.monotonic())

    async def checking(_request):
        async def lines():
            for n in range(4):
                yield f"data: {n} {'closed' if closed else 'open'}\n\n".encode()
                await asyncio.sleep(0.6)

        return StreamingResponse(lines(), media_type="text/event-stream")

    async def run() -> tuple[bytes, float]:
        owner_app = Starlette(routes=[Route("/forever", _forever)], lifespan=lifespan)
        owner = _QuietServer(owner_config(owner_app, "127.0.0.1", _free_port()))
        door = _QuietServer(door_config(Starlette(routes=[Route("/chat", checking)]),
                                        _free_port(), 5))
        task = asyncio.ensure_future(run_both(owner_app, owner, door))
        while not (owner.started and door.started):
            await asyncio.sleep(0.02)
        body = b""
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("GET", f"http://127.0.0.1:{owner.config.port}/forever"):
                async with client.stream(
                        "GET", f"http://127.0.0.1:{door.config.port}/chat") as response:
                    chunks = response.aiter_bytes()
                    body = await chunks.__anext__()
                    started = time.monotonic()
                    os.kill(os.getpid(), signal.SIGTERM)
                    async for chunk in chunks:
                        body += chunk
                await asyncio.wait_for(task, 10)
        return body, closed[0] - started

    body, closed_after = asyncio.run(run())
    assert body.count(b"open") == 4 and b"closed" not in body, body
    assert closed_after > 1.5, f"the model client closed {closed_after:.1f}s into the drain"
