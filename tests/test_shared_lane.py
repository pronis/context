"""The shared lane: this box using a model a friend lends it, through the friend's guest door.

The friend's box is a real guest door over a fake llama-server, reached through an in-process
transport that answers by host, the way Tailscale would; a hand-written peer stands in where a
test needs a refusal, a timeout or an unreachable box.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import replace
from unittest.mock import Mock

import anyio
import httpx
import pytest
from starlette.requests import ClientDisconnect

from context import remotes
from context.app import create_app
from context.cloud import CloudConfig
from context.egress import LOCAL_ONLY_ENV, Privacy
from context.guests import STRICT_HEADER, create_guest_app
from context.remotes import read_remotes, shared_target
from context.wire import both
from tests.conftest import CLOUD_KEY, TOKEN
from tests.test_guest_door import (
    CHAT,
    LOGIN,
    SHARING,
    ModelServer,
    _gone_before_the_first_byte,
    chat,
    talk,
    within,
)

PEER = "friend.tail1234.ts.net"
EVE = "eve.tail1234.ts.net"
REMOTES = {"remotes": {"friend": {"url": f"https://{PEER}:18710"}}}
OWNER = {"authorization": f"Bearer {TOKEN}"}
LLAMA_KEY = "llama-key-that-must-stay-home"


class Llama(ModelServer):
    """This box's llama-server. The list is streamed, as a real server's body is: a response
    built from `json=` is already read and cannot go through the proxy's byte stream."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/models":
            return await super().handle_async_request(request)

        async def body():
            yield json.dumps({"object": "list", "data": [{"id": self.alias}]}).encode()

        return httpx.Response(200, headers={"content-type": "application/json"}, content=body())


class Net(httpx.AsyncBaseTransport):
    """The owner app's one client: peers by host, everything else is the local llama-server.

    `seen` holds the headers each peer request carried as the owner app sent them, before the
    Tailscale login a real serve would add."""

    def __init__(self, local: httpx.AsyncBaseTransport) -> None:
        self.local = local
        self.peers: dict[str, httpx.AsyncBaseTransport] = {}
        self.seen: list[tuple[str, str, dict[str, str], bytes]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        peer = self.peers.get(request.url.host)
        if peer is None:
            return await self.local.handle_async_request(request)
        request.read()
        self.seen.append((request.method, request.url.path, dict(request.headers), request.content))
        return await peer.handle_async_request(request)


class Door(httpx.AsyncBaseTransport):
    """A friend's guest door, with the Tailscale login its serve would put on the request."""

    def __init__(self, app, login: str = LOGIN["tailscale-user-login"]) -> None:
        self.inner = httpx.ASGITransport(app=app)
        self.login = login

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.headers["tailscale-user-login"] = self.login
        return await self.inner.handle_async_request(request)


class Peer(httpx.AsyncBaseTransport):
    """A hand-written peer: a status and body, an error to raise, or a delay."""

    def __init__(self, status=200, body=None, error=None, delay=0.0, on_request=None) -> None:
        self.status, self.body, self.error = status, body, error
        self.delay, self.on_request = delay, on_request

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.on_request:
            self.on_request(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return httpx.Response(self.status, json=self.body)


def refusal(message: str, code: str) -> dict:
    return {"error": {"message": message, "type": "invalid_request_error", "code": code}}


@pytest.fixture
def friend_model() -> ModelServer:
    return ModelServer()


@pytest.fixture
def friend_door(config, tmp_path, friend_model, sharing_file):
    """The friend's side: its own owner app (for the gate and the client) and its door."""
    sharing_file.write_text(json.dumps(SHARING))
    theirs = replace(config, db_path=tmp_path / "friend.sqlite3")
    owner = create_app(theirs, httpx.AsyncClient(transport=friend_model))
    return create_guest_app(theirs, owner.state.gate, owner.state.client)


@pytest.fixture
def net() -> Net:
    return Net(Llama())


@pytest.fixture
def remotes_on(remotes_file, net, friend_door):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Door(friend_door)


@pytest.fixture
def owner(config, net):
    return create_app(config, httpx.AsyncClient(transport=net))


def asked(model: str = "shared/friend/model-a", content: str = "hello", **extra) -> dict:
    return {**chat(content), "model": model, **extra}


async def post(app, body: dict, headers: dict | None = None) -> httpx.Response:
    async with talk(app) as owner:
        return await within(owner.post(CHAT, json=body, headers=headers or OWNER))


def exchanges(config) -> list[sqlite3.Row]:
    db = sqlite3.connect(config.db_path)
    db.row_factory = sqlite3.Row
    return db.execute("SELECT * FROM exchanges ORDER BY id").fetchall()


# --- the lane --------------------------------------------------------------------------------


async def test_a_shared_model_streams_back_through_the_friends_door(
    owner, remotes_on, net, friend_model
):
    response = await post(owner, asked())

    assert response.status_code == 200
    assert b'"content":"hi"' in response.content and b"[DONE]" in response.content
    # It went to the friend's llama-server and never to this box's own.
    assert len(friend_model.chats) == 1
    assert net.local.chats == []
    assert [(m, p) for m, p, _, _ in net.seen] == [("POST", CHAT)]


async def test_the_remote_gets_the_bare_model_name_and_the_strict_header(
    owner, remotes_on, net, friend_model
):
    await post(owner, asked())

    _, _, headers, body = net.seen[0]
    assert json.loads(body)["model"] == "model-a"
    assert headers[STRICT_HEADER] == "1"
    assert headers["content-type"] == "application/json"


async def test_no_credential_of_this_box_reaches_the_remote(
    owner, remotes_on, net, backend_key_file
):
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text(LLAMA_KEY)
    owner_app = create_app(owner.state.config, owner.state.client)

    await post(
        owner_app,
        asked(),
        {**OWNER, "x-api-key": TOKEN, "cookie": f"s={TOKEN}", "x-pronis-task": "t"},
    )

    assert net.seen, "the request never reached the peer"
    for _, _, headers, body in net.seen:
        assert {"authorization", "x-api-key", "cookie", "x-pronis-task"}.isdisjoint(headers)
        assert TOKEN not in str(headers) + body.decode()
        assert LLAMA_KEY not in str(headers) + body.decode()


async def test_the_models_listing_carries_no_credential_either(
    owner, remotes_on, net, backend_key_file
):
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text(LLAMA_KEY)
    owner_app = create_app(owner.state.config, owner.state.client)
    async with talk(owner_app) as client:
        await within(client.get("/v1/models?shared=only", headers=OWNER))

    assert [(m, p) for m, p, _, _ in net.seen] == [("GET", "/v1/models")]
    assert "authorization" not in net.seen[0][2]
    assert net.seen[0][3] == b""


async def test_the_body_is_redacted_and_the_egress_row_is_written_before_the_send_and_resolved(
    owner, config, net, remotes_file
):
    remotes_file.write_text(json.dumps(REMOTES))
    rows_at_send: list[list[dict]] = []

    def at_send(_request: httpx.Request) -> None:
        rows_at_send.append(owner.state.ledger.egress_entries())

    net.peers[PEER] = Peer(
        status=200, body={"choices": [{"message": {"content": "ok"}}]}, on_request=at_send
    )

    response = await post(owner, asked(content=f"my key is {CLOUD_KEY}"))

    assert response.status_code == 200
    assert CLOUD_KEY not in net.seen[0][3].decode()
    assert "[redacted:openrouter-key]" in net.seen[0][3].decode()
    (pending,) = rows_at_send[0]
    assert pending["model_requested"] == "shared/friend/model-a"
    assert pending["model_answered"] is None
    (done,) = owner.state.ledger.egress_entries()
    assert done["purpose"] == "shared"
    assert done["service"] == PEER
    assert done["model_answered"] == "shared/friend/model-a" and done["model_match"] == "match"


async def test_a_caller_gone_before_the_first_byte_still_resolves_the_row_as_unreported(
    owner, remotes_on
):
    with pytest.raises(ClientDisconnect):
        await owner(*_gone_before_the_first_byte(CHAT, asked(), OWNER))
    await asyncio.sleep(0.05)

    (row,) = owner.state.ledger.egress_entries()
    assert row["model_answered"] is None and row["model_match"] == "unreported"
    assert exchanges(owner.state.config)[-1]["status"] == 499


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("end", ["disconnect", "cancel", "cancel_race", "race", "refusal", "body"])
async def test_caller_leaves_during_remote_send(
    owner, remotes_file, net, config, monkeypatch, end, stream
):
    remotes_file.write_text(json.dumps(REMOTES))
    waiting, gone, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    results, finishes = [], []
    readers = []
    settle, finish = remotes.settle_egress, owner.state.store.finish

    def resolved(*args, **kwargs):
        results.append(kwargs)
        settle(*args, **kwargs)

    def finished(*args, **kwargs):
        finishes.append(kwargs)
        finish(*args, **kwargs)

    monkeypatch.setattr(remotes, "settle_egress", resolved)
    monkeypatch.setattr(owner.state.store, "finish", finished)

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            waiting.set()
            await asyncio.Event().wait()
            yield b"never"

        async def aclose(self):
            closed.set()

    async def peer(request):
        readers.append(asyncio.current_task())
        if end == "body":
            return httpx.Response(200, headers={"content-type": "application/json"}, stream=Body())
        if end == "refusal":
            return httpx.Response(503, stream=Body())
        waiting.set()
        if end == "race":
            await gone.wait()
            return httpx.Response(200, stream=Body())
        if end == "cancel_race":
            caller.cancel()
            return httpx.Response(200, stream=Body())
        try:
            await asyncio.Event().wait()
            raise AssertionError("the peer should have been cancelled")
        finally:
            closed.set()

    net.peers[PEER] = httpx.MockTransport(peer)
    scope, first, _ = _gone_before_the_first_byte(CHAT, asked(stream=stream), OWNER)
    statuses = []
    body = await first()

    async def receive():
        nonlocal body
        if body:
            request, body = body, None
            return request
        readers.append(asyncio.current_task())
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    caller = asyncio.create_task(owner(scope, receive, send))
    await within(waiting.wait())
    if end.startswith("cancel"):
        if end == "cancel":
            caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
    else:
        gone.set()
        await asyncio.wait_for(caller, 1)
        assert statuses == [499]
    assert closed.is_set()
    assert len(readers) == 2 and all(reader.done() for reader in readers)
    assert [f["status"] for f in finishes] == [499]
    assert [(r["status"], r["answered"]) for r in results] == [(499, None)]
    assert exchanges(config)[-1]["status"] == 499
    assert owner.state.ledger.egress_entries()[0]["model_match"] == "unreported"


@pytest.mark.parametrize("phase", ["disconnect", "body", "cancel", "receive", "error", "close"])
async def test_raw_cancellation_joins_remote_cleanup(
    owner, remotes_file, net, config, monkeypatch, phase
):
    remotes_file.write_text(json.dumps(REMOTES))
    waiting, gone = asyncio.Event(), asyncio.Event()
    cleanup_started, release, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
    readers = []
    closed = asyncio.Event()
    finish = Mock(wraps=owner.state.store.finish)
    settle = Mock(wraps=remotes.settle_egress)
    monkeypatch.setattr(owner.state.store, "finish", finish)
    monkeypatch.setattr(remotes, "settle_egress", settle)

    async def cleanup():
        # Like httpcore, shield the return of a connection to its pool.
        with anyio.CancelScope(shield=True):
            cleanup_started.set()
            await release.wait()
            released.set()

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            waiting.set()
            try:
                await asyncio.Event().wait()
                yield b"never"
            finally:
                if phase == "body":
                    await cleanup()

        async def aclose(self):
            if phase == "close":
                await cleanup()
            closed.set()

    async def peer(request):
        readers.append(asyncio.current_task())
        if phase in ("body", "close"):
            return httpx.Response(200, stream=Body())
        waiting.set()
        if phase == "receive":
            return httpx.Response(200, stream=Body())
        if phase == "error":
            raise httpx.ReadTimeout("no headers")
        try:
            await asyncio.Event().wait()
            raise AssertionError("the peer should have been cancelled")
        finally:
            await cleanup()

    net.peers[PEER] = httpx.MockTransport(peer)
    scope, first, send = _gone_before_the_first_byte(CHAT, asked(stream=phase == "receive"), OWNER)
    body = await first()

    async def receive():
        nonlocal body
        if body:
            request, body = body, None
            return request
        readers.append(asyncio.current_task())
        try:
            await gone.wait()
            return {"type": "http.disconnect"}
        finally:
            if phase in ("receive", "error"):
                await cleanup()

    caller = asyncio.create_task(owner(scope, receive, send))
    await within(waiting.wait())
    if phase == "cancel":
        caller.cancel()
    elif phase in ("disconnect", "body", "close"):
        gone.set()
    await within(cleanup_started.wait())
    caller.cancel()
    await asyncio.sleep(0)
    caller.cancel()
    await asyncio.sleep(0)
    joined = not caller.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, 1)
    assert released.is_set() and joined
    assert len(readers) == 2 and all(reader.done() for reader in readers)
    if phase in ("receive", "body", "close"):
        assert closed.is_set()
    finish.assert_called_once()
    settle.assert_called_once()
    assert finish.call_args.kwargs["status"] == settle.call_args.kwargs["status"] == 499
    assert settle.call_args.kwargs["answered"] is None
    (exchange,) = exchanges(config)
    assert exchange["status"] == 499


async def test_the_exchange_is_recorded_without_the_credential(owner, remotes_on, config):
    await post(owner, asked())

    exchange = exchanges(config)[-1]
    assert exchange["upstream"] == f"https://{PEER}:18710/v1/chat/completions#model-a"
    assert exchange["status"] == 200
    assert b"[DONE]" in exchange["response_body"]
    assert TOKEN not in exchange["request_headers"]


async def test_the_shared_lane_has_no_money_cap_and_no_ledger_spend(owner, remotes_on, config):
    await post(owner, asked())

    assert owner.state.ledger.spent_today() == 0.0


async def test_a_plain_model_still_goes_to_the_local_llama_server(owner, remotes_on, net):
    response = await post(owner, asked(model="hai-local"))

    assert response.status_code == 200
    assert len(net.local.chats) == 1 and net.seen == []


# --- failures ---------------------------------------------------------------------------------


async def test_any_shared_goes_to_the_first_model_a_remote_lends(
    owner, remotes_on, net, friend_model
):
    response = await post(owner, asked(model="any-shared"))

    assert response.status_code == 200
    assert len(friend_model.chats) == 1 and net.local.chats == []
    chats = [json.loads(body) for m, p, _, body in net.seen if p == CHAT]
    assert [c["model"] for c in chats] == ["model-a"]


async def test_any_shared_with_no_remote_lending_is_a_503_with_nothing_sent(owner, config, net):
    response = await post(owner, asked(model="any-shared"))

    assert response.status_code == 503
    assert response.json()["error"]["message"] == "no remote lends a model right now"
    assert net.local.chats == [] and owner.state.ledger.egress_entries() == []


async def test_an_unknown_remote_is_a_404_with_nothing_sent(owner, remotes_on, net):
    response = await post(owner, asked(model="shared/nobody/model-a"))

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "remote_unknown"
    assert "nobody" in response.json()["error"]["message"]
    assert net.seen == [] and owner.state.ledger.egress_entries() == []


async def test_an_unreachable_remote_is_a_502_that_names_it_and_closes_its_row(
    owner, remotes_file, net
):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Peer(error=httpx.ConnectTimeout("no route"))

    response = await post(owner, asked())

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "remote_unreachable"
    assert error["message"].startswith("friend: not reachable")
    (row,) = owner.state.ledger.egress_entries()
    assert row["model_match"] == "unreported"


async def test_read_timeout_is_not_a_connection_failure(owner, remotes_file, net, config):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Peer(error=httpx.ReadTimeout("no headers"))
    response = await post(owner, asked())
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "read_timeout"
    assert exchanges(config)[-1]["status"] == 504
    (row,) = owner.state.ledger.egress_entries()
    assert row["model_answered"] is None and row["model_match"] == "unreported"


@pytest.mark.parametrize("omit_stream", [False, True], ids=["false", "omitted"])
async def test_slow_whole_reply_can_outlast_stream_header_budget(
    owner, remotes_file, net, config, monkeypatch, omit_stream
):
    remotes_file.write_text(json.dumps(REMOTES))
    monkeypatch.setattr(remotes.TALK_TIMEOUT, "read", 0.0)
    answer = {"choices": [{"message": {"content": "hi"}}]}

    async def peer(request):
        await asyncio.sleep(0)  # Cross the stream deadline before returning headers.
        return httpx.Response(200, json=answer)

    net.peers[PEER] = httpx.MockTransport(peer)
    body = asked(stream=False)
    if omit_stream:
        del body["stream"]
    response = await post(owner, body)
    assert response.status_code == 200
    assert response.json() == answer
    (exchange,) = exchanges(config)
    (row,) = owner.state.ledger.egress_entries()
    assert exchange["status"] == 200 and row["model_match"] == "match"


@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("stream", [True, False, None], ids=["stream", "whole", "omitted"])
async def test_only_interactive_streams_have_a_read_deadline(
    owner, remotes_file, net, background, stream
):
    remotes_file.write_text(json.dumps(REMOTES))
    seen: list[dict] = []
    net.peers[PEER] = Peer(
        body={}, on_request=lambda request: seen.append(request.extensions["timeout"])
    )

    headers = {**OWNER, "x-pronis-priority": "background"} if background else OWNER
    body = asked(stream=stream)
    if stream is None:
        del body["stream"]
    await post(owner, body, headers)

    assert seen[0]["connect"] == 5.0
    if background or not stream:
        assert seen[0]["read"] is None
    else:
        assert seen[0]["read"] == 570.0


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (503, "sharing_off", "the owner is not sharing the model right now"),
        (401, "unauthenticated", "no Tailscale identity on the request"),
        (403, "not_a_guest", "this login is not on the owner's guest list"),
        (403, "model_not_shared", "the loaded model is not one the owner shares"),
        (404, "model_not_found", "the owner now shares model-b, not model-a"),
        (429, "daily_cap", "daily token cap reached"),
    ],
)
async def test_a_remotes_own_refusal_passes_through_with_its_name_on_it(
    owner, remotes_file, net, status, code, message
):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Peer(status=status, body=refusal(message, code))

    response = await post(owner, asked())

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["message"] == f"friend: {message}"
    (row,) = owner.state.ledger.egress_entries()
    assert row["model_match"] == "unreported"


async def test_a_remote_that_answers_with_something_else_is_still_named(owner, remotes_file, net):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Peer(status=500, body=["not", "an", "error"])

    response = await post(owner, asked())

    assert response.status_code == 500
    assert response.json()["error"] == {
        "message": "friend: HTTP 500",
        "type": "invalid_request_error",
        "code": "remote_error",
    }


async def test_a_real_door_that_is_not_sharing_refuses_through_the_lane(
    owner, remotes_on, sharing_file
):
    sharing_file.write_text(json.dumps({**SHARING, "on": False}))

    response = await post(owner, asked())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "sharing_off"
    assert response.json()["error"]["message"].startswith("friend: ")


async def test_a_model_name_the_remote_no_longer_shares_names_the_current_one(
    owner, remotes_on, friend_model, net
):
    friend_model.file = "model-a.gguf"

    named = await post(owner, asked(model="shared/friend/model-b"))
    bare = await post(owner, asked(model="shared/friend"))

    for response in (named, bare):
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "model_not_found"
        message = response.json()["error"]["message"]
        assert message.startswith("friend: the owner now shares model-a")
    assert friend_model.chats == []


async def test_privacy_mode_refuses_a_remote_that_is_not_exempt(
    config, remotes_file, net, friend_door
):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Door(friend_door)
    private = replace(
        config,
        upstream="http://127.0.0.1:8080",
        cloud=CloudConfig(),
        privacy=Privacy(local_only=True),
    )
    refused = create_app(private, httpx.AsyncClient(transport=net))
    allowed = create_app(
        replace(private, privacy=Privacy(local_only=True, exempt=(PEER,))),
        httpx.AsyncClient(transport=net),
    )

    barred = await post(refused, asked())
    through = await post(allowed, asked())

    assert barred.status_code == 403
    assert barred.json()["error"]["code"] == "privacy_mode"
    assert through.status_code == 200
    assert len([s for s in net.seen if s[0] == "POST"]) == 1


async def test_privacy_mode_for_the_cloud_only_lets_a_friends_box_through(
    config, remotes_file, net, friend_door
):
    """`PRONIS_CONTEXT_LOCAL_ONLY=cloud`, what a new box ships with (pronis D.199): a friend's
    box is a person the owner chose, so it answers; strict (`=1`) is the test above."""
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Door(friend_door)
    private = replace(config, upstream="http://127.0.0.1:8080", cloud=CloudConfig(),
                      privacy=Privacy.from_env({LOCAL_ONLY_ENV: "cloud"}))
    assert private.privacy.local_only and not private.privacy.strict
    app = create_app(private, httpx.AsyncClient(transport=net))

    async with talk(app) as client:
        listed = await within(client.get("/v1/models?shared=only", headers=OWNER))
    lent = {m["id"]: m["pronis_shared"] for m in listed.json()["data"]}

    assert lent["shared/friend/model-a"].get("available") is not False, lent
    assert (await post(app, asked())).status_code == 200


# --- the strict header on the door ------------------------------------------------------------


async def test_a_strict_caller_is_refused_any_model_but_the_loaded_one(
    friend_door, friend_model, sharing_file
):
    sharing_file.write_text(json.dumps(SHARING))
    async with talk(friend_door) as guest:
        strict = {**LOGIN, STRICT_HEADER: "1"}
        other = await guest.post(CHAT, headers=strict, json={**chat(), "model": "something-else"})
        missing = await guest.post(
            CHAT, headers=strict, json={"messages": chat()["messages"], "stream": True}
        )
        exact = await guest.post(CHAT, headers=strict, json={**chat(), "model": "model-a"})
        folded = await guest.post(CHAT, headers=strict, json={**chat(), "model": "MODEL-A"})

    for refused in (other, missing):
        assert refused.status_code == 404
        assert refused.json()["error"]["code"] == "model_not_found"
        assert "model-a" in refused.json()["error"]["message"]
    assert exact.status_code == 200 and folded.status_code == 200
    assert len(friend_model.chats) == 2


async def test_an_older_friend_box_is_held_to_the_model_it_named_by_its_old_header(
    friend_door, friend_model, sharing_file
):
    """A box before the rename sends only the old spelling; ignoring it serves another model."""
    sharing_file.write_text(json.dumps(SHARING))
    old = next(name for name in both(STRICT_HEADER, "1") if name != STRICT_HEADER)
    async with talk(friend_door) as guest:
        other = await guest.post(CHAT, headers={**LOGIN, old: "1"},
                                 json={**chat(), "model": "something-else"})
        models = await guest.get("/v1/models", headers={**LOGIN, old: "1"})

    assert other.status_code == 404 and other.json()["error"]["code"] == "model_not_found"
    assert models.status_code == 200
    assert friend_model.chats == []


async def test_without_the_header_a_placeholder_model_is_still_served(
    friend_door, friend_model, sharing_file
):
    sharing_file.write_text(json.dumps(SHARING))
    async with talk(friend_door) as guest:
        plain = await guest.post(CHAT, headers=LOGIN, json={**chat(), "model": "gpt-4"})
        off = await guest.post(
            CHAT, headers={**LOGIN, STRICT_HEADER: "0"}, json={**chat(), "model": "gpt-4"}
        )

    assert plain.status_code == 200 and off.status_code == 200
    assert len(friend_model.chats) == 2


# --- the model list ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_remotes", [False, True])
async def test_the_plain_list_is_the_local_server_and_any_local(
    owner, remotes_file, net, with_remotes
):
    # A remote is never asked here: the engine's 2-second health probe reads this list,
    # and an offline friend took 3 seconds to give up on, so the engine never started.
    # `any-local` is this proxy's own name, so it is added without asking anyone.
    if with_remotes:
        remotes_file.write_text(json.dumps(REMOTES))
        net.peers[PEER] = Peer(body={"data": []}, delay=5)
    async with talk(owner) as client:
        answer = await within(client.get("/v1/models", headers=OWNER))
    async with httpx.AsyncClient(transport=net.local) as direct:
        expected = await direct.get("http://upstream.invalid:8080/v1/models")

    local = expected.json()["data"]
    assert local and answer.status_code == 200
    assert answer.json()["data"] == [*local, {"id": "any-local", "object": "model",
                                              "owned_by": "pronis-context"}]
    assert net.seen == []


async def test_the_list_needs_the_same_token_as_the_rest(owner, remotes_on, net):
    async with talk(owner) as client:
        nothing = await client.get("/v1/models")
        wrong = await client.get("/v1/models", headers={"authorization": "Bearer nope"})

    assert nothing.status_code == wrong.status_code == 401
    assert net.seen == []


async def test_a_live_remote_and_a_dead_one_show_in_one_list(owner, remotes_file, net, friend_door):
    remotes_file.write_text(
        json.dumps({"remotes": {**REMOTES["remotes"], "eve": {"url": f"https://{EVE}"}}})
    )
    net.peers[PEER] = Door(friend_door)
    net.peers[EVE] = Peer(error=httpx.ConnectError("down"))

    async with talk(owner) as client:
        answer = await within(client.get("/v1/models?shared=only", headers=OWNER))

    entries = {m["id"]: m for m in answer.json()["data"]}
    assert list(entries) == ["shared/friend/model-a", "shared/eve", "shared/any"]
    assert entries["shared/friend/model-a"] == {
        "id": "shared/friend/model-a",
        "object": "model",
        "owned_by": "friend",
        "pronis_shared": {"remote": "friend", "available": True},
        "pronis_load": {"loaded": True, "waiting": 0},  # the friend's door says so, as counts
    }
    assert entries["shared/eve"] == {
        "id": "shared/eve",
        "object": "model",
        "owned_by": "eve",
        "pronis_shared": {"remote": "eve", "available": False,
                       "reason": "offline (that box is off, or Tailscale is off on this one)"},
    }


async def test_a_remote_that_refuses_or_shares_nothing_says_so(
    owner, remotes_file, net, friend_door, friend_model, sharing_file
):
    remotes_file.write_text(
        json.dumps({"remotes": {**REMOTES["remotes"], "eve": {"url": f"https://{EVE}"}}})
    )
    net.peers[PEER] = Door(friend_door)
    net.peers[EVE] = Peer(status=403, body=refusal("this login is not on the owner's list", "x"))
    friend_model.file = "unshared.gguf"

    async with talk(owner) as client:
        answer = await within(client.get("/v1/models?shared=only", headers=OWNER))

    reasons = {
        m["owned_by"]: m["pronis_shared"]["reason"]
        for m in answer.json()["data"]
        if "reason" in m.get("pronis_shared", {})
    }
    assert reasons == {
        "friend": "shares no model right now",
        "eve": "this login is not on the owner's list",
    }


async def test_a_slow_remote_is_given_up_on_and_the_others_are_asked_at_once(
    owner, remotes_file, net, monkeypatch
):
    monkeypatch.setattr(remotes, "LIST_SECONDS", 0.2)
    names = ("friend", "eve", "ann")
    remotes_file.write_text(
        json.dumps({"remotes": {n: {"url": f"https://{n}.tail1234.ts.net"} for n in names}})
    )
    for n in names:
        net.peers[f"{n}.tail1234.ts.net"] = Peer(body={"data": []}, delay=5)

    started = time.monotonic()
    async with talk(owner) as client:
        answer = await within(client.get("/v1/models?shared=only", headers=OWNER))

    assert time.monotonic() - started < 1.0
    unavailable = [m for m in answer.json()["data"] if m.get("pronis_shared")]
    assert len(unavailable) == 3
    assert {m["pronis_shared"]["reason"] for m in unavailable} == {"did not answer in time"}


async def test_the_friends_list_alone_never_asks_the_local_server(
    config, remotes_on, net, friend_door
):
    # On a box that loads its model when needed, asking llama-server for its list loads it:
    # opening the cockpit's menu must not.
    local: list[str] = []
    net.local = Peer(on_request=lambda r: local.append(r.url.path))
    owner = create_app(config, httpx.AsyncClient(transport=net))
    async with talk(owner) as client:
        answer = await within(client.get("/v1/models?shared=only", headers=OWNER))
        nothing = await client.get("/v1/models?shared=only")

    assert answer.status_code == 200 and nothing.status_code == 401
    assert [m["id"] for m in answer.json()["data"]] == ["shared/friend/model-a", "shared/any"]
    assert local == []


async def test_the_friends_list_alone_is_empty_with_no_remotes(config, net):
    local: list[str] = []
    net.local = Peer(on_request=lambda r: local.append(r.url.path))
    owner = create_app(config, httpx.AsyncClient(transport=net))
    async with talk(owner) as client:
        answer = await within(client.get("/v1/models?shared=only", headers=OWNER))

    assert answer.status_code == 200
    assert answer.json() == {"object": "list", "data": []}
    assert local == []


# --- the file ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [None, "not json", "[]", "{}", '{"remotes": []}', '{"remotes": {"friend": "https://x.ts.net"}}'],
)
def test_a_missing_or_malformed_remotes_file_is_no_remotes(remotes_file, text):
    if text is not None:
        remotes_file.write_text(text)

    assert read_remotes() == {}


@pytest.mark.parametrize(
    "url",
    [
        "http://friend.tail1234.ts.net:18710",
        "https://friend.example.com",
        "https://ts.net",
        "https://friend.ts.net.evil.com",
        "https://evil.com#.ts.net",
        "https://" + "user:pw" + "@friend.tail1234.ts.net",
        "https://friend.tail1234.ts.net/v1",
        "https://friend.tail1234.ts.net?x=1",
        "https://PEER.tail1234.ts.net:99999",
        "https://127.0.0.1:18710",
        "friend.tail1234.ts.net",
        7,
        None,
    ],
)
def test_only_an_https_tailnet_host_is_a_remote(remotes_file, url):
    remotes_file.write_text(json.dumps({"remotes": {"friend": {"url": url}}}))

    assert read_remotes() == {}


def test_names_and_urls_are_checked_one_entry_at_a_time(remotes_file):
    good = {"url": "https://ann.tail1234.ts.net:18710/"}
    remotes_file.write_text(
        json.dumps(
            {
                "remotes": {
                    "a friend": good,
                    "-friend": good,
                    "a" * 33: good,
                    "ba/d": good,
                    "": good,
                    "ann": good,
                    "bob-2": {"url": "https://bob.tail1234.ts.net"},
                    "broken": {"url": "http://x"},
                }
            }
        )
    )

    assert read_remotes() == {
        "ann": "https://ann.tail1234.ts.net:18710",
        "bob-2": "https://bob.tail1234.ts.net",
    }


def test_the_file_is_read_again_on_every_call(remotes_file):
    assert read_remotes() == {}
    remotes_file.write_text(json.dumps(REMOTES))
    assert read_remotes() == {"friend": f"https://{PEER}:18710"}
    remotes_file.write_text("{")
    assert read_remotes() == {}


@pytest.mark.parametrize(
    ("model", "target"),
    [
        ("shared/friend/model-a", ("friend", "model-a")),
        ("shared/friend/org/model-a", ("friend", "org/model-a")),
        ("shared/friend", ("friend", "")),
        ("shared/", None),
        ("sharedx/friend/m", None),
        ("hai-local", None),
        ("", None),
        (None, None),
    ],
)
def test_which_model_names_belong_to_the_lane(model, target):
    assert shared_target(model) == target


async def test_the_window_of_a_lent_model_is_the_one_the_friends_door_lists(
    owner, remotes_file, net
):
    # The friend's door lists `context_length` (guests.py); the coding agent sizes by it.
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Peer(body={"object": "list", "data": [
        {"id": "model-a", "object": "model", "context_length": 65536}]})  # fmt: skip
    async with talk(owner) as c:
        found = {m: (await within(c.get("/v1/window", params={"model": m}, headers=OWNER))).json()
                 for m in ("shared/friend/model-a", "any-shared")}
    assert found == {m: {"model": m, "window": 65536, "source": "shared"} for m in found}


async def test_any_shared_from_the_menu_goes_to_a_friend_when_no_box_of_the_owners_lends(
    owner, remotes_on, net, friend_model
):
    async with talk(owner) as client:
        listed = (await within(client.get("/v1/models?shared=only", headers=OWNER))).json()
    (pick,) = [m for m in listed["data"] if m["id"] == "shared/any"]
    assert pick["pronis_shared"] == {"remote": "friend", "available": True, "any": True,
                                  "label": "model-a"}  # fmt: skip

    response = await post(owner, asked(model="shared/any"))

    assert response.status_code == 200
    assert len(friend_model.chats) == 1 and net.local.chats == []


async def test_any_shared_from_the_menu_with_nothing_lent_is_a_503_and_no_menu_row(
    owner, config, net
):
    async with talk(owner) as client:
        listed = (await within(client.get("/v1/models?shared=only", headers=OWNER))).json()
    assert [m for m in listed["data"] if m["id"] == "shared/any"] == []

    response = await post(owner, asked(model="shared/any"))

    assert response.status_code == 503
    assert response.json()["error"]["message"].startswith("no shared model is free right now")
    assert net.local.chats == [] and owner.state.ledger.egress_entries() == []


async def test_any_shared_from_the_menu_at_the_local_talk_limit_never_goes_to_a_friend(
    owner, remotes_on, net, friend_model, talk_ceiling_file
):
    talk_ceiling_file.write_text(json.dumps({"ceiling": "local"}))

    response = await post(owner, asked(model="shared/any"))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "talk_ceiling"
    assert "none of the owner's own boxes is free" in response.json()["error"]["message"]
    assert friend_model.chats == [] and net.local.chats == []


# --- a conversation holding the owner's private material ---------------------------------------

PRIVATE = {**OWNER, "x-pronis-taint": "external,user_private"}


@pytest.mark.parametrize("model", ["shared/friend/model-a", "any-shared", "shared/any"])
async def test_a_private_conversation_never_reaches_a_friend_unapproved(
    owner, remotes_on, net, friend_model, model
):
    response = await post(owner, asked(model=model), PRIVATE)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "private_context"
    assert friend_model.chats == []
    assert [p for m, p, _, _ in net.seen if m == "POST"] == []


async def test_the_owners_yes_lets_it_go_to_the_friend(owner, remotes_on, net, friend_model):
    response = await post(owner, asked(), {**PRIVATE, "x-pronis-private-ok": "1"})

    assert response.status_code == 200
    assert len(friend_model.chats) == 1
    # The labels stay home: the friend's door sees neither header.
    (_, _, sent, _) = [s for s in net.seen if s[0] == "POST"][0]
    assert sent and not [name for name in sent if name.endswith(("-taint", "-private-ok"))]


@pytest.mark.parametrize("model", ["shared/friend/model-a", "any-shared", "shared/any"])
async def test_friends_too_lets_a_private_conversation_reach_a_friend_unasked(
    owner, remotes_on, net, friend_model, sharing_file, model
):
    sharing_file.write_text(json.dumps({**SHARING, "private_talks": "friends"}))

    response = await post(owner, asked(model=model), PRIVATE)

    assert response.status_code == 200
    assert len(friend_model.chats) == 1
    (_, _, sent, _) = [s for s in net.seen if s[0] == "POST"][0]
    assert sent and not [name for name in sent if name.endswith(("-taint", "-private-ok"))]


@pytest.mark.parametrize("setting", ["this_box", "own_boxes", "yes", True, None])
async def test_anything_but_friends_too_keeps_asking(
    owner, remotes_on, friend_model, sharing_file, setting
):
    sharing_file.write_text(json.dumps({**SHARING, "private_talks": setting}))

    response = await post(owner, asked(), PRIVATE)

    assert response.json()["error"]["code"] == "private_context"
    assert friend_model.chats == []


@pytest.mark.parametrize("taint", ["", "external,chat"])
async def test_a_conversation_with_nothing_private_goes_as_before(
    owner, remotes_on, friend_model, taint
):
    response = await post(owner, asked(), {**OWNER, "x-pronis-taint": taint})

    assert response.status_code == 200 and len(friend_model.chats) == 1


async def test_a_private_conversation_still_runs_on_this_box(owner, remotes_on, net):
    response = await post(owner, asked(model="hai-local"), PRIVATE)

    assert response.status_code == 200
    assert len(net.local.chats) == 1 and net.seen == []


@pytest.mark.parametrize("body,code", [
    (None, "empty_response"),
    ({"choices": []}, "empty_response"),
    ({"choices": [{"message": {"content": ""}}]}, "empty_response"),
    (refusal("private detail", "owner_busy"), "owner_busy"),
    ({"error": {"type": "queue_timeout"}}, "queue_timeout"),
    ({"choices": [{"message": {"tool_calls": [{"id": "call1"}]}}]}, None),
])
async def test_whole_remote_answer_is_checked_before_headers(
    owner, remotes_file, net, config, body, code
):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = Peer(body=body)
    response = await post(owner, asked(stream=False))
    (row,) = owner.state.ledger.egress_entries()
    assert exchanges(config)[-1]["status"] == response.status_code
    if code:
        assert response.is_error and response.json()["error"]["code"] == code
        assert b"private detail" not in response.content
        assert row["model_match"] == "unreported"
    else:
        assert response.status_code == 200 and response.json() == body
        assert row["model_match"] == "match"


@pytest.mark.parametrize("stream", [False, True], ids=["background", "requested-sse"])
@pytest.mark.parametrize("wire,code", [
    (b"", "empty_response"),
    (b'{"error":{"code":"owner_busy","message":"private detail"}}', "owner_busy"),
    (b'{"choices":[{"message":{"content":"hi"}}]}', None),
])
async def test_unread_json_reply_is_checked_before_handoff(
    owner, remotes_file, net, config, stream, wire, code
):
    remotes_file.write_text(json.dumps(REMOTES))

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for start in range(0, len(wire), 3):
                yield wire[start:start + 3]

    def peer(request):
        if not stream:
            assert request.extensions["timeout"]["read"] is None
        return httpx.Response(200, headers={"content-type": "application/json"}, stream=Body())

    net.peers[PEER] = httpx.MockTransport(peer)
    headers = OWNER if stream else {**OWNER, "x-pronis-priority": "background"}
    response = await post(owner, asked(stream=stream), headers)
    (row,) = owner.state.ledger.egress_entries()
    (exchange,) = exchanges(config)
    if code:
        assert response.status_code == exchange["status"] == 502
        assert response.json()["error"]["code"] == code
        assert b"private detail" not in response.content
        assert row["model_answered"] is None and row["model_match"] == "unreported"
    else:
        assert response.status_code == exchange["status"] == 200
        assert response.json() == json.loads(wire) and row["model_match"] == "match"


async def test_empty_200_does_not_claim_an_answer(owner, remotes_file, net, config):
    remotes_file.write_text(json.dumps(REMOTES))
    net.peers[PEER] = httpx.MockTransport(lambda _: httpx.Response(200, content=b""))
    response = await post(owner, asked())
    assert b"empty_response" in response.content
    assert exchanges(config)[-1]["status"] == 502
    (row,) = owner.state.ledger.egress_entries()
    assert row["model_answered"] is None and row["model_match"] == "unreported"


@pytest.mark.parametrize("phase", ["headers", "body", "whole", "active"])
async def test_stream_deadline_and_transport_timeouts_but_not_heartbeats_fail(
    owner, remotes_file, net, config, monkeypatch, phase
):
    remotes_file.write_text(json.dumps(REMOTES))
    monkeypatch.setattr(remotes.TALK_TIMEOUT, "read", 0.0)

    async def stream():
        yield b": queued 1\n\n"
        if phase in ("body", "whole"):
            # A transport can still report a timeout independently of our policy.
            raise httpx.ReadTimeout("no more tokens")
        for _ in range(6):
            await asyncio.sleep(0)
            yield b": queued 0\n\n"
        yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'

    async def answer(request):
        if phase == "headers":
            await asyncio.sleep(0)
        content_type = "application/json" if phase == "whole" else "text/event-stream"
        return httpx.Response(200, headers={"content-type": content_type}, content=stream())

    net.peers[PEER] = httpx.MockTransport(answer)
    response = await post(owner, asked(stream=phase != "whole"))
    (row,) = owner.state.ledger.egress_entries()
    (exchange,) = exchanges(config)
    if phase == "active":
        assert b'"ok"' in response.content and row["model_match"] == "match"
        assert exchange["status"] == 200
    else:
        assert response.status_code == (200 if phase == "body" else 504)
        assert b"read_timeout" in response.content
        assert row["model_answered"] is None and row["model_match"] == "unreported"
        assert exchange["status"] == 504


@pytest.mark.parametrize("case", [
    "queued", "partial", "error", "only_done", "legacy", "tool", "finish", "named", "plain",
])
async def test_remote_stream_requires_an_answer_and_terminal_signal(
    owner, remotes_file, net, config, case
):
    remotes_file.write_text(json.dumps(REMOTES))
    text = 'data: {"choices":[{"delta":{"content":"hé"}}]}\r\n\r\n'
    done = "data: [DONE]\r\n\r\n"
    failure = 'data: {"error":{"type":"queue_timeout"}}\r\n\r\n'
    tool = 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a"}]}}]}\r\n\r\n'
    finish = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\r\n\r\n'
    frames = {"queued": "", "partial": text, "only_done": done, "plain": text,
              "named": text + 'event: error\r\ndata: {"code":"owner_busy"}\r\n\r\n' + done,
              "error": text + failure + done, "legacy": text + done,
              "tool": tool + done, "finish": text + finish}
    wire = (": queued 1\r\n\r\n" + frames[case]).encode()

    async def pieces():
        for byte in wire:
            yield bytes([byte])

    mime = "text/plain" if case == "plain" else "text/event-stream; charset=utf-8"
    net.peers[PEER] = httpx.MockTransport(lambda _: httpx.Response(
        200, headers={"content-type": mime}, content=pieces()))
    response = await post(owner, asked())
    assert response.status_code == 200 and response.content.startswith(b": queued 1")
    (row,) = owner.state.ledger.egress_entries()
    if case in ("legacy", "tool", "finish"):
        assert row["model_match"] == "match"
        assert response.text.splitlines() == wire.decode().splitlines()
    else:
        assert row["model_answered"] is None and row["model_match"] == "unreported"
        assert exchanges(config)[-1]["status"] >= 400
        assert response.content.count(b'"error"') == response.content.count(b"[DONE]") == 1
        assert response.content.index(b'"error"') < response.content.index(b"[DONE]")
        if case == "error":
            assert b"queue_timeout" in response.content
        if case == "named":
            assert b"owner_busy" in response.content
