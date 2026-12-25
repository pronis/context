"""The guest door: what a shared-model guest can and cannot reach, and who goes first."""

from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
from dataclasses import replace

import httpx
import pytest
from starlette.requests import ClientDisconnect

from context import guest_research
from context.app import create_app
from context.guests import (
    ALLOWED_FIELDS,
    LOGIN_HEADER,
    SOURCES_LABEL,
    WEB_SEARCH_NOTE,
    Gate,
    GuestUsage,
    create_guest_app,
    drop_usage_frames,
    gpu_users,
    guest_body,
    read_sharing,
)
from tests.conftest import TOKEN

CHAT = "/v1/chat/completions"
LOGIN = {"tailscale-user-login": "friend@github"}
SECRET_TEXT = "the-guest-prompt-nobody-may-keep"
USAGE_FRAME = b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}\n\n'
SHARING = {
    "on": True,
    "models": ["model-a"],
    "guests": {"friend@github": {"daily_tokens": 100}},
}


class ModelServer(httpx.AsyncBaseTransport):
    """A llama-server with one model loaded. A chat whose last message says `slow` stops after
    its first chunk until `go` is set; `closed` is set when the reader walks away mid-answer."""

    def __init__(self) -> None:
        # llama-server answers to an alias; only /props names the weights it loaded.
        self.alias = "hai-local"
        self.answer = "hi"
        self.finish = False  # a real server ends its content with a finish_reason chunk
        self.file: str | None = "model-a.gguf"
        self.n_ctx: int | None = None  # llama-server's window, under `default_generation_settings`
        self.chats: list[httpx.Request] = []
        self.listed = 0
        self.probed: list[str] = []
        self.go = asyncio.Event()
        self.closed = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        if request.url.path == "/v1/models":
            self.listed += 1

            # Streamed as a real server's is: the proxy passes it on with `aiter_raw`.
            async def listing():
                yield json.dumps({"data": [{"id": self.alias}]}).encode()

            return httpx.Response(200, headers={"content-type": "application/json"},
                                  content=listing())  # fmt: skip
        if request.url.path == "/props" and self.file:
            props: dict = {"model_path": f"/models/{self.file}"}
            if self.n_ctx:
                props["default_generation_settings"] = {"n_ctx": self.n_ctx}
            return httpx.Response(200, json=props)
        if request.url.path != CHAT:
            # /tokenize, /slots: the owner's app probes them, the door never does.
            self.probed.append(request.url.path)
            return httpx.Response(404, json={})
        self.chats.append(request)
        sent = json.loads(request.content)
        slow = sent["messages"][-1]["content"] == "slow"

        async def whole():
            try:
                yield b'{"choices":[{"message":{"content":%s}}],' % json.dumps(self.answer).encode()
                if slow:
                    await self.go.wait()
                yield b'"usage":{"prompt_tokens":7,"completion_tokens":3}}'
            except (asyncio.CancelledError, GeneratorExit):
                self.closed.set()
                raise

        if not sent.get("stream"):
            return httpx.Response(200, headers={"content-type": "application/json"},
                                  content=whole())  # fmt: skip

        async def body():
            try:
                text = json.dumps(self.answer).encode()
                yield b'data: {"choices":[{"delta":{"content":%s}}]}\n\n' % text
                if self.finish:
                    yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                if slow:
                    await self.go.wait()
                yield USAGE_FRAME
                yield b"data: [DONE]\n\n"
            except (asyncio.CancelledError, GeneratorExit):
                self.closed.set()
                raise

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())


@pytest.fixture
def model() -> ModelServer:
    return ModelServer()


@pytest.fixture
def sharing(sharing_file):
    def write(**changes) -> None:
        sharing_file.write_text(json.dumps({**SHARING, **changes}))

    write()
    return write


@pytest.fixture
def owner_app(config, model):
    return create_app(config, httpx.AsyncClient(transport=model))


@pytest.fixture
def door(config, owner_app):
    return create_guest_app(config, owner_app.state.gate, owner_app.state.client)


def talk(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ctx")


def chat(content: str = "hello", **extra) -> dict:
    return {"model": "whatever", "messages": [{"role": "user", "content": content}],
            "stream": True, **extra}  # fmt: skip


def owner_chat(owner, content: str = "owner") -> asyncio.Task:
    return asyncio.ensure_future(
        owner.post(CHAT, json=chat(content), headers={"authorization": f"Bearer {TOKEN}"})
    )


async def within(awaitable):
    """A gate that leaks hangs a request forever; fail instead of hanging the suite."""
    return await asyncio.wait_for(awaitable, 5)


async def settle() -> None:
    await asyncio.sleep(0.05)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", CHAT),
        ("POST", "/v1/models"),
        ("GET", "/v1/context/search"),
        ("GET", "/v1/context/sessions/x"),
        ("POST", "/v1/context/compactions/1/restore"),
        ("GET", "/v1/cloud/ledger"),
        ("GET", "/v1/cloud/egress"),
        ("GET", "/v1/tokens/spent"),
        ("GET", "/v1/guests/usage"),
        ("GET", "/v1/guests/queue"),
        ("GET", "/healthz"),
        ("GET", "/slots"),
        ("POST", "/lora-adapters"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/infill"),
        ("DELETE", CHAT),
    ],
)
async def test_every_other_route_is_404_even_for_a_valid_guest(door, sharing, model, method, path):
    async with talk(door) as guest:
        response = await guest.request(method, path, headers=LOGIN, json=chat())

    assert response.status_code == 404
    assert model.chats == [] and model.probed == []


@pytest.mark.parametrize(
    "text",
    [None, "not json", "[]", '{"on": "yes"}', '{"on": 1, "models": ["model-a"]}'],
)
async def test_missing_or_malformed_sharing_file_is_off(door, sharing_file, model, text):
    if text is not None:
        sharing_file.write_text(text)
    async with talk(door) as guest:
        response = await guest.post(CHAT, headers=LOGIN, json=chat())

    assert response.status_code == 503
    assert model.chats == []


def test_malformed_guest_entries_are_absent_not_unlimited(sharing_file):
    sharing_file.write_text(
        json.dumps(
            {
                "on": True,
                "policy": "sideways",
                "models": ["a", 7],
                "guests": {
                    "ok@x": {"daily_tokens": 5},
                    "str@x": {"daily_tokens": "5"},
                    "bool@x": {"daily_tokens": True},
                    "zero@x": {"daily_tokens": 0},
                    "bare@x": 5,
                    "nocap@x": {},
                    "unlimited@x": {"daily_tokens": None},
                },
            }
        )
    )

    settings = read_sharing()

    # Only an explicit null is unlimited: a guest entry with no cap at all stays out.
    assert settings.guests == {"ok@x": 5, "unlimited@x": None}
    assert settings.models == ("a",)
    assert settings.policy == "finish"


async def test_no_identity_unknown_login_unshared_model_and_spent_cap_are_refused(
    door, owner_app, sharing, model
):
    async with talk(door) as guest:
        # A bearer token is not an identity here; only the Tailscale header is.
        bearer = await guest.post(CHAT, headers={"authorization": f"Bearer {TOKEN}"}, json=chat())
        stranger = await guest.post(
            CHAT, headers={"tailscale-user-login": "stranger@github"}, json=chat()
        )
        model.file = "other-model.gguf"
        unshared = await guest.post(CHAT, headers=LOGIN, json=chat())
        listing = await guest.get("/v1/models", headers=LOGIN)
        model.file = "model-a.gguf"
        door.state.usage.add("friend@github", "model-a", 60, 40)
        capped = await guest.post(CHAT, headers=LOGIN, json=chat())

    assert [r.status_code for r in (bearer, stranger, unshared, capped)] == [401, 403, 403, 429]
    assert listing.json()["data"] == []
    assert model.chats == [] and model.probed == []


async def test_models_lists_the_loaded_weights_by_name_only_when_shared(door, sharing, model):
    async with talk(door) as guest:
        shared = await guest.get("/v1/models", headers=LOGIN)
        model.file = "other.gguf"
        unshared = await guest.get("/v1/models", headers=LOGIN)

    assert [m["id"] for m in shared.json()["data"]] == ["model-a"]
    assert unshared.json()["data"] == []


class Counting(ModelServer):
    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request.url.path)
        return await super().handle_async_request(request)


async def _listing(config, *, backend: str) -> tuple[httpx.Response, list[str]]:
    model = Counting()
    owner = create_app(replace(config, llama_backend=backend), httpx.AsyncClient(transport=model))
    door = create_guest_app(owner.state.config, owner.state.gate, owner.state.client)
    async with talk(door) as guest:
        return await within(guest.get("/v1/models", headers=LOGIN)), model.asked


async def test_an_asleep_model_is_listed_from_the_owners_list_without_waking_it(config, sharing):
    # Asking llama-server's socket-activated endpoint loads a model unloaded until needed, so a
    # friend opening their menu would load it; a closed backend port means it sleeps.
    sharing(models=["model-a.gguf"])
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    answer, asked = await _listing(config, backend=f"127.0.0.1:{port}")

    assert answer.status_code == 200
    assert [m["id"] for m in answer.json()["data"]] == ["model-a"]
    assert asked == []


async def test_an_awake_model_is_still_checked_against_what_is_loaded(config, sharing):
    sharing(models=["other"])
    server = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        answer, asked = await _listing(config, backend=f"127.0.0.1:{port}")
    finally:
        server.close()

    assert answer.json()["data"] == []
    assert asked == ["/v1/models", "/props"]


async def test_the_window_is_listed_awake_and_still_known_asleep(config, sharing):
    # The guest app sizes its prompts by `context_length`; a friend's menu opened while the
    # owner's model sleeps must still carry the window it had when it last ran.
    sharing(models=["model-a.gguf"])
    server = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
    awake_port = server.sockets[0].getsockname()[1]
    model = Counting()
    model.n_ctx = 65536
    try:
        owner = create_app(replace(config, llama_backend=f"127.0.0.1:{awake_port}"),
                           httpx.AsyncClient(transport=model))
        door = create_guest_app(owner.state.config, owner.state.gate, owner.state.client)
        async with talk(door) as guest:
            awake = await within(guest.get("/v1/models", headers=LOGIN))
    finally:
        server.close()
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        asleep_port = closed.getsockname()[1]
    asleep, asked = await _listing(config, backend=f"127.0.0.1:{asleep_port}")

    assert awake.json()["data"] == [
        {"id": "model-a", "object": "model", "context_length": 65536,
         "pronis_load": {"loaded": True, "waiting": 0}}]
    assert asleep.json()["data"] == [
        {"id": "model-a", "object": "model", "context_length": 65536,
         "pronis_load": {"loaded": False, "waiting": 0}}]  # asleep: listed, not loaded
    assert asked == []


async def test_sharing_the_alias_does_not_share_whatever_weights_are_loaded(door, sharing, model):
    sharing(models=["hai-local"])
    async with talk(door) as guest:
        listing = await guest.get("/v1/models", headers=LOGIN)
        refused = await guest.post(CHAT, headers=LOGIN, json=chat())
        model.file = None  # a server that names no file is matched by the id it answers to
        by_id = await guest.get("/v1/models", headers=LOGIN)

    assert listing.json()["data"] == [] and refused.status_code == 403
    assert [m["id"] for m in by_id.json()["data"]] == ["hai-local"]
    assert model.chats == []


async def test_a_guest_asking_for_the_model_shared_before_is_told_the_current_one(
    door, sharing, model
):
    sharing(models=["model-a", "model-b"])
    model.file = "model-b.gguf"
    async with talk(door) as guest:
        stale = await guest.post(CHAT, headers=LOGIN, json=chat(model="model-a"))
        current = await guest.post(CHAT, headers=LOGIN, json=chat(model="model-b"))
        placeholder = await guest.post(CHAT, headers=LOGIN, json=chat(model="gpt-4o"))

    assert stale.status_code == 404
    assert "model-b" in stale.json()["error"]["message"]
    assert (current.status_code, placeholder.status_code) == (200, 200)
    assert [json.loads(r.content)["model"] for r in model.chats] == ["hai-local", "hai-local"]


async def test_only_allowlisted_fields_reach_the_model_and_usage_is_forced(
    door, sharing, model, backend_key_file
):
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text("fake-llama-key")
    junk = {
        "id_slot": 3, "lora": [{"id": 0}], "cache_prompt": True, "grammar": "root ::= x",
        "n_probs": 5, "samplers": ["top_k"], "n": 4, "stream_options": {"include_usage": False},
    }  # fmt: skip
    async with talk(door) as guest:
        await guest.post(
            CHAT,
            headers={**LOGIN, "authorization": "Bearer guest-supplied", "x-extra": "1"},
            json=chat(temperature=0.2, **junk),
        )

    (upstream_request,) = model.chats
    sent = json.loads(upstream_request.content)
    assert sent["temperature"] == 0.2
    assert set(sent) <= set(ALLOWED_FIELDS)
    assert not set(junk) - {"stream_options"} & set(sent)
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["model"] == "hai-local"
    assert upstream_request.headers["authorization"] == "Bearer fake-llama-key"
    assert "tailscale-user-login" not in upstream_request.headers
    assert "x-extra" not in upstream_request.headers


async def test_a_guest_waits_while_an_owner_request_is_in_flight(door, owner_app, sharing, model):
    async with talk(owner_app) as owner, talk(door) as guest:
        owner_call = owner_chat(owner, "slow")
        await settle()
        guest_call = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat()))
        await settle()
        assert len(model.chats) == 1 and not guest_call.done()

        model.go.set()
        await within(owner_call)
        answer = await within(guest_call)

    assert len(model.chats) == 2
    assert b"[DONE]" in answer.content


async def test_stop_policy_cuts_a_running_guest_stream_when_the_owner_starts(
    door, owner_app, sharing, model
):
    sharing(policy="stop")
    async with talk(owner_app) as owner, talk(door) as guest:
        guest_call = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat("slow")))
        await settle()
        owner_reply = await within(owner_chat(owner))
        cut = await within(guest_call)
        again = await within(guest.post(CHAT, headers=LOGIN, json=chat()))

    assert owner_reply.status_code == 200
    assert b'"type": "owner_priority"' in cut.content
    assert cut.content.rstrip().endswith(b"data: [DONE]")
    assert b'"usage"' not in cut.content
    assert model.closed.is_set()
    # The cut answer is counted (no usage frame arrived: estimated), and the model is free again.
    assert b"[DONE]" in again.content
    assert _rows(door) == [(SLOW_ESTIMATE, 1), (7, 3)]


# chat("slow")'s messages as JSON, at four bytes a token: what a cut answer's prompt costs.
SLOW_ESTIMATE = len(json.dumps([{"role": "user", "content": "slow"}])) // 4


def _rows(door) -> list[tuple[int, int]]:
    return door.state.usage._db.execute(
        "SELECT prompt_tokens, completion_tokens FROM guest_usage ORDER BY rowid"
    ).fetchall()


async def test_stop_policy_cuts_a_non_streamed_answer_too(door, owner_app, sharing, model):
    sharing(policy="stop")
    async with talk(owner_app) as owner, talk(door) as guest:
        guest_call = asyncio.ensure_future(
            guest.post(CHAT, headers=LOGIN, json=chat("slow", stream=False))
        )
        await settle()
        owner_reply = await within(owner_chat(owner))
        cut = await within(guest_call)

    assert owner_reply.status_code == 200
    assert (cut.status_code, cut.json()["error"]["type"]) == (503, "owner_priority")
    assert model.closed.is_set()
    assert _rows(door) == [(SLOW_ESTIMATE, 0)]


async def test_a_stream_hides_the_forced_usage_frame_unless_the_guest_asked_for_it(
    door, sharing, model
):
    # llama-server's usage frame has `"choices": []`, which an OpenAI client that never asked
    # for it indexes and fails on ("list index out of range" in the desktop app).
    async with talk(door) as guest:
        plain = await within(guest.post(CHAT, headers=LOGIN, json=chat()))
        asked = await within(guest.post(
            CHAT, headers=LOGIN, json=chat(stream_options={"include_usage": True})
        ))  # fmt: skip

    # Every frame names the model that answered (the card's file), compact as llama-server writes.
    assert plain.content == (
        b'data: {"choices":[{"delta":{"content":"hi"}}],"model":"model-a"}\n\ndata: [DONE]\n\n'
    )
    assert USAGE_FRAME.replace(b"}\n\n", b',"model":"model-a"}\n\n') in asked.content
    assert _rows(door) == [(7, 3), (7, 3)]  # both counted from the frame the door read


def test_usage_frames_are_dropped_across_chunk_boundaries():
    frames = USAGE_FRAME + b'data: {"choices":[{"delta":{}}]}\n\n' + b"data: [DONE]\n\n"
    kept, rest = b"", b""
    for i in range(0, len(frames), 5):  # five bytes at a time: frames split anywhere
        out, rest = drop_usage_frames(rest + frames[i : i + 5])
        kept += out
    assert kept + rest == b'data: {"choices":[{"delta":{}}]}\n\ndata: [DONE]\n\n'


async def test_a_non_streamed_answer_is_counted_from_its_usage(door, sharing, model):
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=chat(stream=False)))

    assert answer.status_code == 200
    assert answer.json()["usage"]["completion_tokens"] == 3
    assert _rows(door) == [(7, 3)]


async def test_an_answer_is_no_longer_than_the_owners_max_tokens(door, sharing, model):
    sharing(max_tokens=50)
    async with talk(door) as guest:
        for extra in ({"max_tokens": 1000}, {"max_completion_tokens": 10}, {}, {"max_tokens": "x"}):
            await within(guest.post(CHAT, headers=LOGIN, json=chat(**extra)))

    sent = [json.loads(r.content) for r in model.chats]
    assert [s["max_tokens"] for s in sent] == [50, 10, 50, 50]
    assert not any("max_completion_tokens" in s for s in sent)


async def test_one_request_per_login_running_or_queued(door, owner_app, sharing, model):
    async with talk(owner_app) as owner, talk(door) as guest:
        owner_call = owner_chat(owner, "slow")
        await settle()
        queued = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat()))
        await settle()
        while_queued = await within(guest.post(CHAT, headers=LOGIN, json=chat()))
        model.go.set()
        await within(owner_call)
        await within(queued)
        model.go = asyncio.Event()
        running = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat("slow")))
        await settle()
        while_running = await within(guest.post(CHAT, headers=LOGIN, json=chat()))
        model.go.set()
        await within(running)
        after = await within(guest.post(CHAT, headers=LOGIN, json=chat()))

    assert [r.json()["error"]["code"] for r in (while_queued, while_running)] == ["busy", "busy"]
    assert (while_queued.status_code, while_running.status_code) == (429, 429)
    assert after.status_code == 200
    assert len(model.chats) == 4  # the owner's, the queued one, the running one, the one after


async def test_a_body_over_the_limit_is_refused_before_it_is_held(door, sharing, model):
    sharing(max_body_bytes=1000)
    async with talk(door) as guest:
        big = await guest.post(CHAT, headers=LOGIN, json=chat("x" * 2000))
        small = await guest.post(CHAT, headers=LOGIN, json=chat("x" * 100))

    assert (big.status_code, big.json()["error"]["code"]) == (413, "too_large")
    assert small.status_code == 200
    assert len(model.chats) == 1


async def test_finish_policy_lets_the_guest_answer_run_to_its_end(door, owner_app, sharing, model):
    async with talk(owner_app) as owner, talk(door) as guest:
        guest_call = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat("slow")))
        await settle()
        owner_call = owner_chat(owner)
        await settle()
        model.go.set()
        answer = await within(guest_call)
        await within(owner_call)

    assert b"owner_priority" not in answer.content
    assert answer.content.endswith(b"data: [DONE]\n\n")
    assert not model.closed.is_set()


async def test_a_guest_chat_leaves_only_token_counts(door, owner_app, config, sharing, model):
    tables = lambda db: {  # noqa: E731
        name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        if name != "guest_usage" and not name.startswith("sqlite_")
    }
    db = sqlite3.connect(config.db_path)
    before = tables(db)
    assert {"exchanges"} <= set(before)
    async with talk(door) as guest:
        await guest.post(CHAT, headers=LOGIN, json=chat(SECRET_TEXT))

    assert tables(db) == before
    assert owner_app.state.store.exchanges() == []
    assert db.execute("SELECT login, model, prompt_tokens, completion_tokens FROM guest_usage"
                      ).fetchall() == [("friend@github", "model-a", 7, 3)]  # fmt: skip
    on_disk = b"".join(p.read_bytes() for p in config.db_path.parent.glob("transcripts.sqlite3*"))
    assert SECRET_TEXT.encode() not in on_disk


def test_usage_is_summed_per_login_and_day(tmp_path):
    from datetime import UTC, datetime

    usage = GuestUsage(tmp_path / "u.sqlite3")
    monday = datetime(2026, 10, 26, 23, 59, tzinfo=UTC)
    tuesday = datetime(2026, 10, 27, 0, 1, tzinfo=UTC)
    usage.add("a@x", "m", 10, 5, now=monday)
    usage.add("a@x", "m", 1, 1, now=monday)
    usage.add("b@x", "m", 100, 100, now=monday)
    usage.add("a@x", "m", 2, 2, now=tuesday)

    assert usage.spent_today("a@x", now=monday) == 17
    assert usage.spent_today("a@x", now=tuesday) == 4
    assert usage.spent_today("b@x", now=monday) == 200
    assert usage.spent_today("nobody@x", now=monday) == 0


async def test_the_owner_mark_is_released_on_every_exit(owner_app, model):
    gate: Gate = owner_app.state.gate
    async with talk(owner_app) as owner:
        await within(owner.post(CHAT, json=chat(), headers={"authorization": f"Bearer {TOKEN}"}))
        assert gate._owners == 0
        owner_app.state.client._transport = httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ConnectError("down"))
        )
        down = await owner.post(CHAT, json=chat(), headers={"authorization": f"Bearer {TOKEN}"})

    assert down.status_code == 502
    assert gate._owners == 0


def _gone_before_the_first_byte(path: str, body: dict, headers: dict):
    """An ASGI 2.4 exchange whose client left while queued: sending the response start fails,
    so Starlette never starts the body generator and its own `finally` never runs."""
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 18710),
        "headers": [(k.encode(), v.encode()) for k, v in
                    {**headers, "content-type": "application/json"}.items()],
    }  # fmt: skip
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.start":
            raise OSError("client gone")

    return scope, receive, send


async def test_a_guest_gone_before_the_first_byte_frees_the_model(door, owner_app, sharing, model):
    gate: Gate = owner_app.state.gate
    with pytest.raises(ClientDisconnect):
        await door(*_gone_before_the_first_byte(CHAT, chat(stream=True), LOGIN))
    assert gate._cancel is None
    await within(gate.admit_guest())  # the next guest gets the model at once


async def test_an_owner_gone_before_the_first_byte_hands_the_mark_back(owner_app, model):
    gate: Gate = owner_app.state.gate
    with pytest.raises(ClientDisconnect):
        await owner_app(
            *_gone_before_the_first_byte(
                CHAT, chat(stream=True), {"authorization": f"Bearer {TOKEN}"}
            )
        )
    assert gate._owners == 0


async def test_a_late_second_release_never_frees_the_next_guest():
    gate = Gate()
    first = await gate.admit_guest()
    gate.release_guest(first)
    second = await within(gate.admit_guest())
    gate.release_guest(first)
    assert gate._cancel is second


async def test_more_requests_per_login_when_the_owner_allows_them(door, sharing, model):
    sharing(requests_per_login=2)
    async with talk(door) as guest:
        first = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat("slow")))
        await settle()
        second = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat()))
        await settle()
        third = await within(guest.post(CHAT, headers=LOGIN, json=chat()))
        model.go.set()
        answers = [await within(first), await within(second)]

    assert (third.status_code, third.json()["error"]["code"]) == (429, "busy")
    assert [a.status_code for a in answers] == [200, 200]


def test_the_door_limits_are_settings_with_safe_defaults(sharing_file):
    sharing_file.write_text(json.dumps({"on": True}))
    defaults = read_sharing()
    sharing_file.write_text(json.dumps(
        {"max_tokens": 9, "max_body_bytes": 99, "requests_per_login": 3}))  # fmt: skip
    chosen = read_sharing()
    sharing_file.write_text(json.dumps(
        {"max_tokens": 0, "max_body_bytes": "big", "requests_per_login": True}))  # fmt: skip
    malformed = read_sharing()

    limits = lambda s: (s.max_tokens, s.max_body_bytes, s.requests_per_login)  # noqa: E731
    assert limits(defaults) == (4096, 4 * 1024 * 1024, 1)
    assert limits(chosen) == (9, 99, 3)
    assert limits(malformed) == limits(defaults)


async def test_the_last_answer_of_the_day_stops_at_the_cap(door, sharing, model):
    door.state.usage.add("friend@github", "model-a", 60, 0)  # 40 of the 100 left
    async with talk(door) as guest:
        await within(guest.post(CHAT, headers=LOGIN, json=chat(max_tokens=1000)))

    assert json.loads(model.chats[0].content)["max_tokens"] == 40


async def test_a_guest_with_no_daily_cap_is_served_past_any_spend(door, sharing, model):
    sharing(max_tokens=50, guests={"friend@github": {"daily_tokens": None}})
    door.state.usage.add("friend@github", "model-a", 10**9, 0)
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=chat(max_tokens=1000)))

    assert answer.status_code == 200
    assert json.loads(model.chats[0].content)["max_tokens"] == 50


async def test_a_guest_gone_while_queued_gets_no_generation(door, owner_app, sharing, model):
    scope, _, _ = _gone_before_the_first_byte(CHAT, chat(stream=False), LOGIN)
    body = json.dumps(chat(stream=False)).encode()
    messages = iter([{"type": "http.request", "body": body, "more_body": False}])
    sent: list[dict] = []

    async def receive():
        # The body, then the client is gone, as uvicorn reports it once the socket closes.
        return next(messages, {"type": "http.disconnect"})

    async def send(message):
        sent.append(message)

    async with talk(owner_app) as owner:
        owner_call = owner_chat(owner, "slow")
        await settle()
        queued = asyncio.ensure_future(door(scope, receive, send))
        await settle()
        model.go.set()
        await within(owner_call)
        await within(queued)

    assert len(model.chats) == 1  # the owner's only
    assert owner_app.state.gate._cancel is None


async def test_a_guest_gone_mid_upload_is_dropped_without_an_error(door, sharing, model):
    scope, _, _ = _gone_before_the_first_byte(CHAT, chat(stream=False), LOGIN)
    half = json.dumps(chat(stream=False)).encode()[:20]
    messages = iter([{"type": "http.request", "body": half, "more_body": True}])
    sent: list[dict] = []

    async def receive():
        return next(messages, {"type": "http.disconnect"})

    async def send(message):
        sent.append(message)

    await within(door(scope, receive, send))

    assert sent[0]["status"] == 499
    assert model.chats == [] and _rows(door) == []


async def test_the_door_keeps_no_access_log_while_the_owners_server_does(capfd):
    # An access line is a time and the friend's tailnet address for every request. The access
    # logger is one per process, and the owner's server configures it to write to stdout.
    import socket

    import uvicorn
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    from context.__main__ import door_config

    ok = PlainTextResponse("ok")
    app = Starlette(routes=[Route(p, lambda _r: ok) for p in ("/door", "/owner")])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        door_port = s.getsockname()[1]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        owner_port = s.getsockname()[1]
    door_server = uvicorn.Server(door_config(app, door_port))
    owner_server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=owner_port))
    tasks = [asyncio.ensure_future(s.serve()) for s in (door_server, owner_server)]
    try:
        while not (door_server.started and owner_server.started):
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient() as client:
            await client.get(f"http://127.0.0.1:{door_port}/door")
            await client.get(f"http://127.0.0.1:{owner_port}/owner")
    finally:
        door_server.should_exit = owner_server.should_exit = True
        await asyncio.gather(*tasks)

    out = capfd.readouterr()
    logged = out.out + out.err
    assert '"GET /owner HTTP/1.1" 200' in logged  # the owner's server does log
    assert "/door" not in logged


def test_only_another_program_on_the_nvidia_device_counts(tmp_path):
    """A game holds /dev/nvidia0; the model's own server does too and is not another program;
    an Electron app's GPU probe holds only nvidiactl and the render node."""
    def proc(pid: str, comm: str, *targets: str) -> None:
        (tmp_path / pid / "fd").mkdir(parents=True)
        (tmp_path / pid / "comm").write_text(comm + "\n")
        for n, target in enumerate(targets):
            (tmp_path / pid / "fd" / str(n)).symlink_to(target)

    proc("10", "game", "/dev/null", "/dev/nvidia0")
    proc("11", "llama-server", "/dev/nvidiactl", "/dev/nvidia0")
    proc("12", "obsidian", "/dev/nvidiactl", "/dev/dri/renderD129", "/dev/nvidia-uvm")
    (tmp_path / "13").mkdir()  # exited between the listing and the read
    (tmp_path / "self").mkdir()
    assert len(list(tmp_path.iterdir())) == 5
    assert gpu_users(tmp_path) == ["game"]


@pytest.mark.parametrize("gpu_yield", [True, False])
async def test_a_program_on_the_card_holds_a_new_guest_answer_back(
    door, sharing, model, monkeypatch, gpu_yield
):
    sharing(gpu_yield=gpu_yield)
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: ["game"])
    async with talk(door) as guest:
        answer = await guest.post(CHAT, headers=LOGIN, json=chat())
        listing = await guest.get("/v1/models", headers=LOGIN)

    assert listing.status_code == 200
    if gpu_yield:
        assert (answer.status_code, answer.json()["error"]["type"]) == (503, "owner_busy")
        assert "game" not in answer.text
        # Refused before the model server was asked anything: asking can load the model.
        assert (model.listed, model.chats) == (1, [])
    else:
        assert b"[DONE]" in answer.content


@pytest.mark.parametrize("policy", ["stop", "finish"])
async def test_a_program_taking_the_card_cuts_a_running_answer_only_under_stop(
    door, owner_app, sharing, model, monkeypatch, policy
):
    sharing(policy=policy)
    owner_app.state.gate._poll_s = 0.01
    users: list[str] = []
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: users)
    async with talk(door) as guest:
        guest_call = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat("slow")))
        await settle()
        users.append("game")
        await settle()
        if policy == "finish":
            model.go.set()
        answer = await within(guest_call)

    assert (b'"type": "owner_priority"' in answer.content) is (policy == "stop")
    assert answer.content.rstrip().endswith(b"data: [DONE]")


def test_a_program_the_owner_names_as_fine_does_not_count(tmp_path, sharing):
    (tmp_path / "proc" / "10" / "fd").mkdir(parents=True)
    (tmp_path / "proc" / "10" / "comm").write_text("game\n")
    (tmp_path / "proc" / "10" / "fd" / "0").symlink_to("/dev/nvidia0")
    (tmp_path / "proc" / "11" / "fd").mkdir(parents=True)
    (tmp_path / "proc" / "11" / "comm").write_text("pronis_voice\n")
    (tmp_path / "proc" / "11" / "fd" / "0").symlink_to("/dev/nvidia0")
    sharing(gpu_ignore=["pronis_voice", 7])

    assert read_sharing().gpu_ignore == ("pronis_voice",)
    assert gpu_users(tmp_path / "proc") == ["game", "pronis_voice"]
    assert gpu_users(tmp_path / "proc", ignore=read_sharing().gpu_ignore) == ["game"]


async def watch(gate: Gate, unloads: list[str]) -> asyncio.Task:
    gate._poll_s = 0.01
    async def unload() -> None:
        unloads.append("unload")
    return asyncio.ensure_future(gate.watch_card(unload))


async def test_a_game_starting_unloads_the_model_once(owner_app, sharing, monkeypatch):
    users: list[str] = []
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: users)
    unloads: list[str] = []
    task = await watch(owner_app.state.gate, unloads)
    await settle()
    assert unloads == []

    users.append("game")
    await settle()
    assert unloads == ["unload"]
    await settle()  # still playing, and whatever loads the model meanwhile stays loaded
    assert unloads == ["unload"]

    users.clear()
    await settle()
    users.append("game")
    await settle()
    assert unloads == ["unload", "unload"]
    task.cancel()


async def test_the_model_unloads_only_once_the_answer_in_flight_ends(
    owner_app, sharing, monkeypatch
):
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: ["game"])
    gate = owner_app.state.gate
    release = gate.owner_start()
    unloads: list[str] = []
    task = await watch(gate, unloads)
    await settle()
    assert unloads == []
    release()
    await settle()
    assert unloads == ["unload"]
    task.cancel()


async def test_gpu_unload_off_leaves_the_model_loaded(owner_app, sharing, monkeypatch):
    sharing(gpu_unload=False)
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: ["game"])
    unloads: list[str] = []
    task = await watch(owner_app.state.gate, unloads)
    await settle()
    assert unloads == []
    task.cancel()


async def test_the_door_watches_the_card_for_as_long_as_it_runs(door, monkeypatch):
    started: list[str] = []

    async def watch_card(_unload) -> None:
        started.append("watching")
        await asyncio.Event().wait()

    monkeypatch.setattr(door.state.gate, "watch_card", watch_card)
    async with door.router.lifespan_context(door):
        await settle()
        assert started == ["watching"]


def _chat(messages, tools=None):
    body = {"messages": messages}
    if tools is not None:
        body["tools"] = tools
    return guest_body(json.dumps(body).encode())


WEB = [{"type": "function", "function": {"name": "web_search"}}]
OTHER = [{"type": "function", "function": {"name": "calculator"}}]


def test_web_search_offer_adds_the_internet_note_to_the_system_message():
    user = {"role": "user", "content": "x"}
    text = _chat([{"role": "system", "content": "Be brief."}, user], WEB)
    system = text["messages"][0]["content"]
    assert system.startswith("Be brief.\n\n") and system.endswith(WEB_SEARCH_NOTE)
    assert text["messages"][1] == user
    parts = _chat([{"role": "system", "content": [{"type": "text", "text": "Be brief."}]}], WEB)
    assert parts["messages"][0]["content"] == [
        {"type": "text", "text": "Be brief."},
        {"type": "text", "text": WEB_SEARCH_NOTE},
    ]
    bare = _chat([{"role": "user", "content": "x"}], WEB)
    assert bare["messages"] == [
        {"role": "system", "content": WEB_SEARCH_NOTE},
        {"role": "user", "content": "x"},
    ]


@pytest.mark.parametrize("tools", [None, [], OTHER])
def test_no_web_search_offer_leaves_the_messages_alone(tools):
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "x"}]
    assert _chat(messages, tools)["messages"] == messages


NEWS = (
    "### Titre\nSource: https://www.lesoir.be/1/a\nSummary: x\n---\n"
    "### Autre\nSource: https://www.rtbf.be/2/b\nSummary: y\n---\n"
)
LISTED = f"{SOURCES_LABEL}\n- https://www.lesoir.be/1/a\n- https://www.rtbf.be/2/b"


def with_news(*, stream: bool, earlier: str = "") -> dict:
    """A guest app's last call of a turn: the question, the search, its results."""
    tool = {"role": "tool", "tool_call_id": "t", "content": NEWS}
    old = [{"role": "tool", "tool_call_id": "o", "content": earlier}] if earlier else []
    return {"model": "whatever", "stream": stream, "messages": [
        {"role": "user", "content": "avant"}, *old,
        {"role": "user", "content": "les infos ?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t"}]}, tool]}  # fmt: skip


def streamed_text(content: bytes) -> str:
    frames = [json.loads(e[6:]) for e in content.split(b"\n\n") if e.startswith(b"data: {")]
    return "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f["choices"])


async def test_a_non_streamed_answer_without_a_cited_url_gets_the_sources(door, sharing, model):
    model.answer = "Voici les infos."
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=with_news(stream=False)))

    assert answer.json()["choices"][0]["message"]["content"] == "Voici les infos." + LISTED
    assert answer.json()["usage"]["completion_tokens"] == 3


async def test_a_streamed_answer_without_a_cited_url_gets_the_sources_as_a_chunk(
    door, sharing, model
):
    model.answer, model.finish = "Voici les infos.", True
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=with_news(stream=True)))

    assert streamed_text(answer.content) == "Voici les infos." + LISTED
    # Before the finish chunk, so a client that stops at finish_reason still shows the list.
    assert answer.content.index(b"lesoir") < answer.content.index(b"finish_reason")
    assert answer.content.endswith(b"data: [DONE]\n\n")


async def test_an_answer_citing_a_source_is_left_alone(door, sharing, model):
    model.answer, model.finish = "Selon https://www.rtbf.be/2/b : ok", True
    async with talk(door) as guest:
        whole = await within(guest.post(CHAT, headers=LOGIN, json=with_news(stream=False)))
        piped = await within(guest.post(CHAT, headers=LOGIN, json=with_news(stream=True)))

    assert whole.json()["choices"][0]["message"]["content"] == model.answer
    assert streamed_text(piped.content) == model.answer


async def test_sources_from_before_the_last_user_message_are_ignored(door, sharing, model):
    model.answer, model.finish = "ok", True
    request = with_news(stream=False, earlier=NEWS)
    request["messages"][-1]["content"] = "rien ici"  # this turn's result lists no source
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=request))

    assert answer.json()["choices"][0]["message"]["content"] == "ok"


async def test_no_tool_results_means_the_answer_is_untouched(door, sharing, model):
    model.answer, model.finish = "ok", True
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=chat(stream=True)))

    assert streamed_text(answer.content) == "ok"
    assert SOURCES_LABEL.encode().strip() not in answer.content


async def test_at_most_five_sources_in_order_without_repeats(door, sharing, model):
    urls = [f"https://x.be/{i}" for i in (1, 2, 1, 3, 4, 5, 6, 7)]
    request = with_news(stream=False)
    request["messages"][-1]["content"] = "\n".join(f"Source: {u}" for u in urls)
    model.answer = "ok"
    async with talk(door) as guest:
        answer = await within(guest.post(CHAT, headers=LOGIN, json=request))

    listed = answer.json()["choices"][0]["message"]["content"].split("\n- ")[1:]
    assert listed == [f"https://x.be/{i}" for i in (1, 2, 3, 4, 5)]


async def test_a_lent_researchs_own_calls_do_not_count_against_the_login(
    config, owner_app, sharing, model
):
    # The research child calls back as the guest who asked, step after step: a chat of that
    # guest landing between two steps cost the research a step (429), and the other way round
    # the guest's chat was refused while a step ran. Only the door's child holds the key.
    researcher = guest_research.Researcher("http://127.0.0.1:18710", LOGIN_HEADER)
    door = create_guest_app(
        config, owner_app.state.gate, owner_app.state.client, researcher=researcher
    )
    child = {**LOGIN, guest_research.KEY_HEADER: researcher.key}
    forged = {**LOGIN, guest_research.KEY_HEADER: "guessed"}
    async with talk(door) as guest:
        running = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat("slow")))
        await settle()
        step = asyncio.ensure_future(guest.post(CHAT, headers=child, json=chat("slow")))
        await settle()
        refused = await within(guest.post(CHAT, headers=forged, json=chat()))
        model.go.set()
        answers = [await within(running), await within(step)]
        model.go = asyncio.Event()
        step = asyncio.ensure_future(guest.post(CHAT, headers=child, json=chat("slow")))
        await settle()
        chat_meanwhile = asyncio.ensure_future(guest.post(CHAT, headers=LOGIN, json=chat()))
        await settle()
        model.go.set()
        answers += [await within(step), await within(chat_meanwhile)]

    assert [a.status_code for a in answers] == [200, 200, 200, 200]
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "busy")


async def test_a_lent_researchs_calls_are_limited_per_login_among_themselves(
    config, owner_app, sharing, model
):
    # The key lifts a step from the guest's own count, not from every count: a research child
    # sending steps in parallel is held to the same requests per login, among its own.
    researcher = guest_research.Researcher("http://127.0.0.1:18710", LOGIN_HEADER)
    door = create_guest_app(
        config, owner_app.state.gate, owner_app.state.client, researcher=researcher
    )
    child = {**LOGIN, guest_research.KEY_HEADER: researcher.key}
    async with talk(door) as guest:
        first = asyncio.ensure_future(guest.post(CHAT, headers=child, json=chat("slow")))
        await settle()
        second = await within(guest.post(CHAT, headers=child, json=chat()))
        model.go.set()
        answered = await within(first)

    assert (second.status_code, second.json()["error"]["code"]) == (429, "busy")
    assert answered.status_code == 200


async def test_the_model_learns_what_it_is_and_where_it_runs(door, sharing, model):
    plain = chat()
    with_system = chat()
    system = {"role": "system", "content": "You are OpenJarvis."}
    with_system["messages"] = [system, *plain["messages"]]
    async with talk(door) as guest:
        await within(guest.post(CHAT, headers=LOGIN, json=plain))
        await within(guest.post(CHAT, headers=LOGIN, json=with_system))

    first, second = (json.loads(r.content)["messages"] for r in model.chats)
    # A conversation with no system prompt gets one; one that has it gets the line at its end,
    # so it stays one system message and the prompt's start (the cached prefix) is unchanged.
    assert first[0]["role"] == "system" and first[1:] == plain["messages"]
    assert second[0]["content"].startswith("You are OpenJarvis.\n\n")
    assert [m["role"] for m in second].count("system") == 1
    for stamp in (first[0]["content"], second[0]["content"]):
        assert "model-a" in stamp and "host's computer" in stamp
        assert "guide-guest-app" in stamp and "not a cloud service" in stamp
        # A friend on the website asks about "this website": the model must know it is one.
        assert "website" in stamp and "cannot see their screen" in stamp
        assert "person's own device" not in stamp  # untrue on the website and the phone
