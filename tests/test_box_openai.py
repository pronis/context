"""A bare OpenAI-compatible server on the tailnet as a box (`kind: "openai"`): plain
`/v1/models` and `/v1/chat/completions` only, its URL the same `https://*.ts.net` check a
friend's remote passes, never the Tiiny's USB range."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from pronis_context.app import create_app
from pronis_context.auth import GATEWAY, SURFACE
from pronis_context.boxes import read_boxes
from tests.conftest import TOKEN
from tests.test_guest_door import CHAT, ModelServer, chat, talk, within

URL = "https://x.tail.ts.net"
OWNER = {"authorization": f"Bearer {TOKEN}"}
COCKPIT = {"authorization": "Bearer surface-only-secret"}
MODEL = "gemma-4-12b"


class LlamaServer(httpx.AsyncBaseTransport):
    """llama-server behind `tailscale serve`: `/v1/models` and a chat, nothing else."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.seen.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": MODEL, "context_window": 8192}]})
        if request.url.path == CHAT and json.loads(request.content)["model"] != MODEL:
            return httpx.Response(404, json={"error": {"message": "model is not loaded"}})
        if request.url.path == CHAT:
            return httpx.Response(200, json={"model": MODEL, "choices": [
                {"message": {"content": "hi"}}], "usage": {"prompt_tokens": 1,
                                                          "completion_tokens": 1}})
        return httpx.Response(404, json={"detail": "Not Found"})


class Net(httpx.AsyncBaseTransport):
    def __init__(self, local, bare) -> None:
        self.local, self.bare = local, bare

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host.endswith(".ts.net"):
            return await self.bare.handle_async_request(request)
        return await self.local.handle_async_request(request)


@pytest.fixture
def bare() -> LlamaServer:
    return LlamaServer()


def own_tailnet(status: dict, *hosts: str, owner: int = 1) -> None:
    """Tailscale says this node's user owns each of `hosts` (owner 1), or another user does."""
    status.update({"Self": {"UserID": 1, "DNSName": "here.tail.ts.net."}, "Peer": {
        str(i): {"UserID": owner, "DNSName": f"{h}.", "Online": True}
        for i, h in enumerate(hosts)}})  # fmt: skip


@pytest.fixture
def box_on(boxes_file, tailnet_status):
    own_tailnet(tailnet_status, "x.tail.ts.net")

    def write(url: str = URL, **entry) -> None:
        boxes_file.write_text(json.dumps({"boxes": {"bare": {"url": url, **entry}}}))

    write(kind="openai")
    return write


@pytest.fixture
def owner(config, bare, backend_key_file):
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text("llama-key")
    both = replace(config, tokens={GATEWAY: TOKEN, SURFACE: "surface-only-secret"})
    return create_app(both, httpx.AsyncClient(transport=Net(ModelServer(), bare)))


@pytest.mark.parametrize(
    "url", ["http://192.168.1.5:8080", "https://example.com", "http://100.64.0.2",
            "http://x.tail.ts.net", "https://100.64.0.2", "https://x.tail.ts.net/v1"],
)
def test_an_openai_box_off_the_tailnet_is_refused(box_on, url):
    box_on(url, kind="openai")
    assert read_boxes() == {}


def test_a_tiiny_box_still_takes_only_the_usb_range(box_on):
    box_on(kind="tiiny")
    assert read_boxes() == {}
    box_on("http://172.16.7.177")
    assert read_boxes()["bare"].kind == "tiiny"
    box_on(kind="llamafile")
    assert read_boxes() == {}


def test_an_openai_box_is_kept_with_its_kind(box_on):
    assert read_boxes()["bare"].kind == "openai"
    assert read_boxes()["bare"].url == URL


async def test_an_openai_box_lists_its_models_and_answers_a_chat(owner, bare, box_on):
    async with talk(owner) as c:
        listed = (await within(c.get("/v1/models", params={"shared": "boxes"},
                                     headers=OWNER))).json()["data"]
        answer = await within(c.post(CHAT, json=chat(model=f"box/bare/{MODEL}", stream=False),
                                     headers=OWNER))
    assert [m["id"] for m in listed] == [f"box/bare/{MODEL}"]
    assert listed[0]["hai_box"]["available"] and listed[0]["hai_box"]["loaded"]
    assert answer.status_code == 200 and b"hi" in answer.content
    (sent,) = [r for r in bare.seen if r.url.path == CHAT]
    body = json.loads(sent.content)
    assert body["model"] == MODEL and "chat_template_kwargs" not in body
    assert "authorization" not in sent.headers  # no key saved, none sent
    assert {r.url.path for r in bare.seen} <= {"/v1/models", CHAT}


async def test_the_queue_says_how_long_a_box_rests_and_how_many_wait(owner, bare, box_on):
    """The cockpit's model menu shows a box's rest counting down and the requests waiting
    for it: the queue route carries each box's pace, not only its gate."""
    box_on(kind="openai", pause_s=30)
    async with talk(owner) as c:
        idle = (await within(c.get("/v1/guests/queue", headers=COCKPIT))).json()
        answer = await within(c.post(CHAT, json=chat(model=f"box/bare/{MODEL}", stream=False),
                                     headers=OWNER))
        rested = (await within(c.get("/v1/guests/queue", headers=COCKPIT))).json()
    assert answer.status_code == 200
    assert idle["boxes"]["bare"]["pace"] == {"busy": False, "waiting": 0, "rest_s": 0.0}
    pace = rested["boxes"]["bare"]["pace"]
    assert (pace["busy"], pace["waiting"]) == (False, 0)
    assert 25 < pace["rest_s"] <= 30


async def test_an_openai_box_gets_its_key_when_one_is_saved(owner, bare, box_on, tmp_path):
    keys = tmp_path / "credentials"
    keys.mkdir(exist_ok=True)
    (keys / "box-bare").write_text("k\n")
    async with talk(owner) as c:
        await within(c.post(CHAT, json=chat(model=f"box/bare/{MODEL}", stream=False),
                            headers=OWNER))
    assert {r.headers.get("authorization") for r in bare.seen} == {"Bearer k"}


async def test_any_local_picks_the_openai_box(owner, bare, box_on):
    async with talk(owner) as c:
        answer = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                     headers=OWNER))
    assert answer.status_code == 200
    assert [json.loads(r.content)["model"] for r in bare.seen if r.url.path == CHAT] == [MODEL]


async def test_loading_on_an_openai_box_is_refused_without_calling_it(owner, bare, box_on):
    async with talk(owner) as c:
        response = await within(c.post("/v1/boxes/bare/load", json={"model": MODEL},
                                       headers=COCKPIT))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "box_kind"
    assert bare.seen == []


async def test_speech_and_images_are_refused_on_an_openai_box(owner, bare, box_on):
    lane = owner.state.boxes
    box = read_boxes()["bare"]
    assert (await lane.load("bare", MODEL)).status_code == 400
    assert (await lane.wake(box, "other-model")).status_code == 503
    assert (await lane._voice("bare", MODEL, lambda b: None)).status_code == 400
    assert bare.seen[-1].url.path == "/v1/models"  # wake listed; nothing started anything


async def test_a_model_the_openai_box_does_not_run_is_its_own_404_never_a_load(
    owner, bare, box_on
):
    async with talk(owner) as c:
        answer = await within(c.post(CHAT, json=chat(model="box/bare/other", stream=False),
                                     headers=OWNER))
    assert answer.status_code == 404 and b"not loaded" in answer.content
    assert {r.url.path for r in bare.seen} <= {"/v1/models", CHAT}


class HeldServer(LlamaServer):
    """The bare server busy on a first chat until `free` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.free = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == CHAT and not self.free.is_set():
            self.seen.append(request)
            await self.free.wait()
            return httpx.Response(200, json={"model": MODEL, "choices": [
                {"message": {"content": "hi"}}], "usage": {}})
        return await super().handle_async_request(request)


async def gone_client(app, body: dict, headers: dict) -> int:
    """A raw ASGI call whose client hangs up right after sending: what a caller's timeout
    looks like to the server. Returns the status the app answers with."""
    sent = [False]

    async def receive():
        if not sent[0]:
            sent[0] = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        return {"type": "http.disconnect"}

    status: list[int] = []

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": CHAT, "raw_path": CHAT.encode(),
             "query_string": b"", "root_path": "", "server": ("127.0.0.1", 18701),
             "client": ("127.0.0.1", 50000),
             "headers": [(k.encode(), v.encode()) for k, v in
                         {"content-type": "application/json", **headers}.items()]}
    await app(scope, receive, send)
    return status[0]


async def test_a_request_whose_caller_left_while_queued_never_reaches_the_box(
        config, backend_key_file, box_on):
    """2026-11-22: a background request timed out on the client after 180 s behind the
    owner's money run, and the door kept it queued and sent it to the Tiiny anyway, for
    nobody, once the run paused. A caller gone by its turn is answered 499 unsent."""
    held = HeldServer()
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text("llama-key")
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: "surface-only-secret"}),
                     httpx.AsyncClient(transport=Net(ModelServer(), held)))
    async with talk(app) as c:
        first = asyncio.ensure_future(c.post(CHAT, headers=OWNER, json=chat(
            model=f"box/bare/{MODEL}", stream=False)))
        await within(asyncio.wait_for(_until(lambda: held.seen), 5))
        late = asyncio.ensure_future(gone_client(
            app, chat(model=f"box/bare/{MODEL}", stream=False),
            {**OWNER, "x-hai-priority": "background"}))
        await asyncio.sleep(0.05)
        assert not late.done()  # waiting its turn behind the owner's chat
        held.free.set()
        assert (await within(first)).status_code == 200
        assert await within(late) == 499
        queue = (await within(c.get("/v1/guests/queue", headers=COCKPIT))).json()
    assert len([r for r in held.seen if r.url.path == CHAT]) == 1
    assert queue["boxes"]["bare"]["owner_requests"] == 0
    assert queue["boxes"]["bare"]["background"] is False


async def _until(ready) -> None:
    while not ready():
        await asyncio.sleep(0.01)


async def test_a_caller_gone_by_its_turn_on_this_card_is_never_sent(config, backend_key_file):
    """The same for this card's own model: answered 499, nothing sent upstream."""
    card = ModelServer()
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text("llama-key")
    app = create_app(replace(config, tokens={GATEWAY: TOKEN, SURFACE: "surface-only-secret"}),
                     httpx.AsyncClient(transport=card))
    status = await within(gone_client(app, chat(model="hai-local", stream=False),
                                      {**OWNER, "x-hai-priority": "background"}))
    assert status == 499
    assert card.chats == []


async def test_an_openai_box_on_a_node_the_owner_does_not_own_is_never_called(
        owner, bare, box_on, tailnet_status):
    """A box skips the fence friends' doors go through (no redaction, no ledger), which holds
    only while its far end is the owner's own: a node a friend shared into his tailnet passes
    the `*.ts.net` check, so an `openai` box must also be one of his own nodes, as `OwnLane`'s
    are. A friend's computer goes in remotes.json."""
    own_tailnet(tailnet_status, "x.tail.ts.net", owner=2)
    async with talk(owner) as c:
        listed = (await within(c.get("/v1/models", params={"shared": "boxes"},
                                     headers=OWNER))).json()["data"]
        answer = await within(c.post(CHAT, json=chat(model=f"box/bare/{MODEL}", stream=False),
                                     headers=OWNER))
    assert answer.status_code == 403
    assert answer.json()["error"]["code"] == "box_not_owned"
    assert not any(m.get("hai_box", {}).get("available") for m in listed)
    assert bare.seen == []
