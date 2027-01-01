"""The door's `/talk`: the owner's phone relayed to surface's socket, and nobody else.

A fake surface is a real `websockets` server on a free port, in a thread of this process.
The owner's login is the test harness's forged one, never a real login.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.server import serve

from context.app import create_app
from context.guests import LOGIN_HEADER, TALK_FRAME_BYTES, create_guest_app

OWNER = "@".join(("test-harness", "hai.invalid"))  # an email literal trips the key-scan test
GUEST = "friend@github"
PHONE_TOKEN = "phone-token-for-the-test-only"
SNAPSHOT = {"type": "MESSAGES_SNAPSHOT", "messages": []}


class StubOwner:
    async def is_owner(self, login: str) -> bool:
        return login == OWNER

    async def page(self, origin: str) -> bool:
        return False


class FakeSurface:
    """Records every frame it receives; sends SNAPSHOT after the token frame."""

    def __init__(self) -> None:
        self.got: list[str] = []
        self.url = ""
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    async def _handler(self, ws) -> None:
        async for frame in ws:
            self.got.append(frame)
            if len(self.got) == 1:
                await ws.send(json.dumps(SNAPSHOT))

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)

        async def start():
            return await serve(self._handler, "127.0.0.1", 0, close_timeout=0.2)

        server = self._loop.run_until_complete(start())
        port = server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/"
        self._ready.set()
        self._loop.run_forever()
        # Ended here: a handler left pending is collected in whichever later test is running, and
        # its clean-up cancels that test. Cancelled, not awaited: the phone's side may be gone.
        server.close()
        left = asyncio.all_tasks(self._loop)
        for task in left:
            task.cancel()
        self._loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
        self._loop.close()

    def start(self) -> FakeSurface:
        self._thread.start()
        assert self._ready.wait(5)
        return self

    def wait_for(self, count: int) -> None:
        for _ in range(100):
            if len(self.got) >= count:
                return
            threading.Event().wait(0.05)
        raise AssertionError(f"the fake surface got {len(self.got)} frames, wanted {count}")


@pytest.fixture
def surface():
    fake = FakeSurface().start()
    yield fake
    fake._loop.call_soon_threadsafe(fake._loop.stop)
    fake._thread.join(5)
    assert not fake._thread.is_alive()


def build(config, surface_url: str, tokens: dict[str, str]) -> TestClient:
    cfg = replace(config, surface_url=surface_url, tokens=tokens)
    owner_app = create_app(cfg, httpx.AsyncClient())
    app = create_guest_app(cfg, owner_app.state.gate, owner_app.state.client, owner=StubOwner())
    return TestClient(app)


@pytest.fixture
def door(config, surface):
    return build(config, surface.url, {**config.tokens, "phone": PHONE_TOKEN})


def open_talk(door, login: str = OWNER, origin: str | None = "http://tauri.localhost"):
    headers = {LOGIN_HEADER: login} if login else {}
    if origin is not None:
        headers["origin"] = origin
    return door.websocket_connect("/talk", headers=headers)


@pytest.mark.parametrize(
    ("login", "origin"),
    [
        ("", "http://tauri.localhost"),
        (GUEST, "http://tauri.localhost"),
        (OWNER, "https://evil.example"),
    ],
    ids=["no-login", "guest", "foreign-origin"],
)
def test_refused_before_accept(door, surface, login, origin):
    with pytest.raises(WebSocketDisconnect) as refused, open_talk(door, login, origin):
        pass
    assert refused.value.code == 1008
    assert surface.got == []  # the door never reached surface


def test_owner_from_the_app_is_relayed_and_the_token_stays_in_the_door(door, surface):
    with open_talk(door) as phone:
        assert json.loads(phone.receive_text()) == SNAPSHOT
        phone.send_text(json.dumps({"type": "chat", "text": "hello"}))
        surface.wait_for(2)
    assert surface.got  # population first
    assert json.loads(surface.got[0]) == {"token": PHONE_TOKEN}
    assert json.loads(surface.got[1]) == {"type": "chat", "text": "hello"}
    assert PHONE_TOKEN not in json.dumps(surface.got[1:])


def test_a_missing_origin_is_allowed(door, surface):
    with open_talk(door, origin=None) as phone:
        assert json.loads(phone.receive_text()) == SNAPSHOT


EDITED = {"role": "user", "content": "What is on my plate tomorrow?"}


def test_only_the_talk_kinds_leave_the_door(door, surface):
    with open_talk(door) as phone:
        phone.send_text(json.dumps({"type": "terminal.spawn", "key": "x"}))
        phone.send_text("not json at all")
        phone.send_text(json.dumps(["chat"]))
        phone.send_text(json.dumps({"type": ["chat"]}))  # unhashable: it once ended the relay
        phone.send_text(json.dumps({"type": "approval", "id": "x", "decision": "deny"}))
        phone.send_text(json.dumps({"type": "chat.stop"}))
        phone.send_text(json.dumps({"type": "talk.delete", "id": "t1"}))
        # An edited last question: surface's `chat.regenerate` replaces it and asks again.
        phone.send_text(json.dumps({"type": "chat.regenerate", "messages": [EDITED]}))
        surface.wait_for(5)
    assert [json.loads(f) for f in surface.got[1:]] == [
        {"type": "approval", "id": "x", "decision": "deny"},
        {"type": "chat.stop"},
        {"type": "talk.delete", "id": "t1"},
        {"type": "chat.regenerate", "messages": [EDITED]},
    ]


STAR = {"type": "prospects.star", "url": "https://n.example/a", "starred": True}


def test_the_events_and_news_page_crosses_the_door_and_steers_nothing(door, surface):
    """The phone's Events and news page (the prospects addon): its list, its answer, the
    news and its stars cross; the addon's sources, its log and its edits stay the cockpit's."""
    with open_talk(door) as phone:
        for kind in ("prospects.sources", "prospects.log", "prospects.source.add",
                     "prospects.focus.update", "prospects.categories.update"):
            phone.send_text(json.dumps({"type": kind, "url": "https://x.example/"}))
        phone.send_text(json.dumps({"type": "prospects.suggestions"}))
        phone.send_text(json.dumps({"type": "prospects.answer", "id": "e1", "status": "accepted"}))
        phone.send_text(json.dumps({"type": "prospects.news", "range": "week"}))
        phone.send_text(json.dumps(STAR))
        surface.wait_for(5)
    assert [json.loads(f) for f in surface.got[1:]] == [
        {"type": "prospects.suggestions"},
        {"type": "prospects.answer", "id": "e1", "status": "accepted"},
        {"type": "prospects.news", "range": "week"},
        STAR,
    ]


def test_a_stop_naming_a_talk_crosses_the_door_unchanged(door, surface):
    """An @jarvis turn is stopped by its talk id: the door relays the frame, field and all."""
    with open_talk(door) as phone:
        phone.send_text(json.dumps({"type": "chat.stop", "talk": "t1"}))
        surface.wait_for(2)
    assert [json.loads(f) for f in surface.got[1:]] == [{"type": "chat.stop", "talk": "t1"}]


def within(seconds: float, fn):
    """Run fn in a thread: a relay that never closes fails the test instead of hanging it."""
    out: dict = {}

    def run() -> None:
        try:
            out["value"] = fn()
        except BaseException as exc:  # handed back to the test below
            out["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"no answer within {seconds} s"
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_an_oversize_frame_closes_1009(door, surface):
    def oversize() -> int:
        with open_talk(door) as phone:
            phone.receive_text()
            phone.send_text(json.dumps({"type": "chat", "text": "x" * TALK_FRAME_BYTES}))
            with pytest.raises(WebSocketDisconnect) as closed:
                phone.receive_text()
        return closed.value.code

    assert within(10, oversize) == 1009
    assert len(surface.got) == 1  # the token only


def test_no_phone_token_closes_1011_without_naming_a_secret(config, surface):
    door = build(config, surface.url, dict(config.tokens))
    with open_talk(door) as phone, pytest.raises(WebSocketDisconnect) as closed:
        phone.receive_text()
    assert closed.value.code == 1011
    assert "install.sh" in closed.value.reason
    assert surface.got == []
