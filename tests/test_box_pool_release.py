"""A box's streamed answer hands its connection back to the shared client's pool however its
reader leaves, the owner's and a guest's, as `test_pool_release.py` checks for this card's model.

On 2026-11-20 a guest's coding agent on the lent Tiiny left one connection checked out per call
it walked away from mid-answer (7 to 30 CLOSE-WAIT sockets in 35 minutes, toward the
100-connection wedge of 2026-11-19): the door's `stream` and `whole` cut their read with
`Task.cancel()`. The owner's box cases never leaked; they stay as the same check on that path.
Chats go to a real keep-alive server so the pool is real; the box's catalogue routes stay on the
fake Tiiny.
"""

from __future__ import annotations

import asyncio
import gc
import ipaddress
import json
from dataclasses import replace

import httpx
import pytest

from pronis_context import boxes
from pronis_context.app import create_app
from pronis_context.auth import GATEWAY, SURFACE
from pronis_context.guests import create_guest_app
from tests import test_box_lane
from tests.conftest import TOKEN
from tests.test_box_lane import KEY, QWEN, SURFACE_TOKEN, Tiiny
from tests.test_guest_door import LOGIN, SHARING
from tests.test_pool_release import CHAT, KeepAliveModel, drive

box_on = test_box_lane.box_on  # the fixture, used here as it is there


class Split(httpx.AsyncBaseTransport):
    """Chats over real sockets to `port`, every other box route to the fake Tiiny."""

    def __init__(self, tiiny: Tiiny, port: int) -> None:
        self.tiiny, self.port = tiiny, port
        self.real = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != CHAT:
            return await self.tiiny.handle_async_request(request)
        assert request.headers.get("authorization") == f"Bearer {KEY}"
        request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=self.port)
        return await self.real.handle_async_request(request)


@pytest.mark.parametrize("leave", ["before-start", "after-first-chunk", "when-done"])
async def test_a_box_chat_reader_leaving_hands_its_connection_back(
    config, box_on, monkeypatch, leave
):
    monkeypatch.setattr(boxes, "USB_NET", ipaddress.ip_network("0.0.0.0/0"))
    model = KeepAliveModel()
    server = await asyncio.start_server(model.serve, "127.0.0.1", 0)
    split = Split(Tiiny(), server.sockets[0].getsockname()[1])
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN}),
                     httpx.AsyncClient(transport=split))  # fmt: skip
    gone = asyncio.Event()
    try:
        async with app.router.lifespan_context(app):
            for _ in range(3):
                if leave == "when-done":
                    model.go.set()  # the whole answer is sent; the reader leaves after it
                ornith = "box/tiiny/Ornith-1.0-35B"
                chat = asyncio.ensure_future(drive(app, leave, gone, model=ornith))
                if leave == "when-done":
                    await asyncio.sleep(0.2)
                    gone.set()
                await chat
                gone.clear()
            for _ in range(5):  # a close handed to a task gets its turn, and nothing holds the task
                gc.collect()
                await asyncio.sleep(0.05)
            held = [repr(c) for c in split.real._pool.connections if "ACTIVE" in repr(c)]
    finally:
        model.go.set()
        server.close()
    # A reader gone before its turn is never sent: a generation then runs for nobody.
    expected = 0 if leave == "before-start" else 3
    assert model.chats == expected, "the box was not asked once per chat"
    assert held == []


@pytest.mark.parametrize("leave", ["after-first-chunk", "after-end"])
async def test_a_guest_box_chat_hands_its_connection_back(config, box_on, sharing_file,
                                                         monkeypatch, leave):  # fmt: skip
    monkeypatch.setattr(boxes, "USB_NET", ipaddress.ip_network("0.0.0.0/0"))
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"]}))
    model = KeepAliveModel()
    server = await asyncio.start_server(model.serve, "127.0.0.1", 0)
    tiiny = Tiiny()
    tiiny.run(QWEN)
    split = Split(tiiny, server.sockets[0].getsockname()[1])
    owner = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN}),
                       httpx.AsyncClient(transport=split))  # fmt: skip
    door = create_guest_app(config, owner.state.gate, owner.state.client, boxes=owner.state.boxes)
    gone = asyncio.Event()
    try:
        async with owner.router.lifespan_context(owner), door.router.lifespan_context(door):
            for _ in range(3):
                if leave == "after-end":
                    model.go.set()
                await drive(door, leave, gone, model="Qwen3-8B", headers=LOGIN)
            for _ in range(5):
                gc.collect()
                await asyncio.sleep(0.05)
            held = [repr(c) for c in split.real._pool.connections if "ACTIVE" in repr(c)]
    finally:
        model.go.set()
        server.close()
    assert model.chats == 3, "the box was not asked once per chat"
    assert held == []
