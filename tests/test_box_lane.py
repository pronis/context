"""The box lane: the owner's own inference box (a Tiiny) beside this box's llama-server.

`Tiiny` is a guess at the real unit, shaped from four third-party clients' source
(docs/plans/2026-10-30-sharing-inference.md, chunk 8) until `machine/scripts/tiiny_probe.py`
has run against one: paths, the busy code and the locked 502 come from there.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace

import httpx
import pytest
from starlette.responses import Response

from context import boxes, gate
from context.app import create_app
from context.auth import GATEWAY, SURFACE
from context.boxes import box_target, read_boxes, usb_url
from context.cloud import CloudConfig
from context.egress import Privacy
from context.guests import create_guest_app
from tests.conftest import TOKEN
from tests.test_guest_door import CHAT, LOGIN, SHARING, ModelServer, chat, talk, within

BOX_IP = "172.16.7.177"
BOX_URL = f"http://{BOX_IP}"
KEY = "box-key-for-the-fake-tiiny"
LLAMA_KEY = "llama-key-that-must-stay-home"
OWNER = {"authorization": f"Bearer {TOKEN}"}
SURFACE_TOKEN = "surface-only-secret"
COCKPIT = {"authorization": f"Bearer {SURFACE_TOKEN}"}
QWEN = "Qwen/Qwen3-8B"


class Tiiny(httpx.AsyncBaseTransport):
    """A Tiiny as the third-party clients describe it: Bearer key on every route, `/v1/models`
    lists what runs, the catalogue and running lists under `/api/v1/models/`, `launch` to
    load, a 200 with code 150004 when busy, 502 everywhere while locked."""

    def __init__(self) -> None:
        self.installed = [
            {"id": QWEN, "type": "main", "context_window": 262144},  # the catalogue says it too
            {"id": "Ornith-1.0-35B", "type": "main", "context_window": 131072},
            {"id": "Qwen-Image", "type": "image"},
        ]
        self.running: list[dict] = [{"model_id": "Ornith-1.0-35B", "type": "main", "port": 9001},
                                    {"model_id": "Qwen-Image", "type": "image", "port": 9002}]
        self.windows = {"Ornith-1.0-35B": 131072}  # `/v1/models` `context_window`, as TiinyOS has
        self.locked = False
        self.busy = False
        self.launch_verb = "launch"
        self.starts_after = 0  # chats refused with 502 after a launch before the model runs
        self.seen: list[httpx.Request] = []
        self.go = asyncio.Event()  # a chat whose last message says `slow` waits for it
        self.script: list[dict | str] | None = None  # a streamed chat answers these SSE frames

    def run(self, model: str) -> None:
        self.running.append({"model_id": model, "type": "main", "port": 9003})

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.seen.append(request)
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"code": 401, "msg": "Unauthorized"})
        if self.locked:
            return httpx.Response(502, text="Bad Gateway")
        path = request.url.path
        loaded = [r["model_id"] for r in self.running]
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": r["model_id"], "supports_chat": r["type"] == "main",
                 **({"context_window": self.windows[r["model_id"]]}
                    if r["model_id"] in self.windows else {})} for r in self.running
            ]})  # fmt: skip
        if path == "/api/v1/models/":
            return httpx.Response(200, json={"data": self.installed})
        if path == "/api/v1/models/running":
            return httpx.Response(200, json={"running": loaded,
                                             "instances": {"running": self.running}})
        for verb in ("launch", "start", "stop"):
            prefix = "/api/v1/models/"
            if path.startswith(prefix) and path.endswith("/" + verb):
                model = path[len(prefix) : -len(verb) - 1]
                if verb == "stop":
                    self.running = [r for r in self.running if r["model_id"] != model]
                    return httpx.Response(200, json={"removed_container_ids": ["c1"]})
                if verb != self.launch_verb:
                    return httpx.Response(404, json={"detail": "Not Found"})
                self.run(model)
                return httpx.Response(200, json={"message": f"start loading {model}"})
        if path != CHAT:
            return httpx.Response(404, json={"detail": "Not Found"})
        sent = json.loads(request.content)
        if self.busy:
            return httpx.Response(200, json={"code": 150004,
                                             "message": "The operation failed to complete."})
        if self.starts_after:
            self.starts_after -= 1
            return httpx.Response(502, text="Bad Gateway")
        if sent["model"] not in loaded:
            return httpx.Response(404, json={"error": {"message": f'"{sent["model"]}" is not '
                                                       "loaded.", "type": "model_not_found"}})
        images = [p["image_url"]["url"] for m in sent["messages"]
                  if isinstance(m["content"], list) for p in m["content"]
                  if p["type"] == "image_url"]  # fmt: skip
        if len(images) > 1:  # what the real 35B did with two images: it fell over
            return httpx.Response(500, json={"error": {"message": "the model crashed"}})
        if not sent.get("stream"):
            said = f"a photo of {images[0]}" if images else "hi"
            return httpx.Response(200, json={"choices": [{"message": {"content": said}}],
                                             "usage": {"prompt_tokens": 5, "completion_tokens": 1}})

        if self.script is not None:
            frames = [f if isinstance(f, str) else "data: " + json.dumps(f) for f in self.script]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content="".join(f + "\n\n" for f in frames).encode())  # fmt: skip

        async def body():
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            if sent["messages"][-1]["content"] == "slow":
                await self.go.wait()
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())


class Net(httpx.AsyncBaseTransport):
    """The owner app's one client: the box by its address, everything else this box's
    llama-server."""

    def __init__(self, local: httpx.AsyncBaseTransport, box: httpx.AsyncBaseTransport) -> None:
        self.local, self.box = local, box

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == BOX_IP:
            return await self.box.handle_async_request(request)
        if request.url.host.startswith("172."):
            raise httpx.ConnectError("no route to host")
        return await self.local.handle_async_request(request)


@pytest.fixture
def tiiny() -> Tiiny:
    return Tiiny()


@pytest.fixture
def llama() -> ModelServer:
    return ModelServer()


@pytest.fixture
def box_on(boxes_file, tmp_path):
    def write(**entry) -> None:
        boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": BOX_URL, **entry}}}))

    write()
    keys = tmp_path / "credentials"
    keys.mkdir(exist_ok=True)
    (keys / "box-tiiny").write_text(KEY + "\n")
    return write


@pytest.fixture
def owner(config, llama, tiiny, backend_key_file):
    backend_key_file.parent.mkdir(parents=True, exist_ok=True)
    backend_key_file.write_text(LLAMA_KEY)
    both = replace(config, tokens={GATEWAY: TOKEN, SURFACE: SURFACE_TOKEN})
    return create_app(both, httpx.AsyncClient(transport=Net(llama, tiiny)))


@pytest.fixture
def door(config, owner):
    return create_guest_app(config, owner.state.gate, owner.state.client, boxes=owner.state.boxes)


def box_chat(content: str = "hello", model: str = QWEN, **extra) -> dict:
    return chat(content, model=f"box/tiiny/{model}", **extra)


# -- boxes.json --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "kept"),
    [
        ("http://172.16.7.177", "http://172.16.7.177"),
        ("http://172.30.0.2:8800/", "http://172.30.0.2:8800"),
        ("http://192.168.1.50", None),  # the LAN: plain HTTP across a shared network
        ("https://172.16.7.177", None),
        ("http://tiiny.local", None),
        ("http://172.16.7.177/v1", None),
        ("http://user:pw@172.16.7.177", None),
        ("http://172.16.7.177?x=1", None),
        ("http://127.0.0.1", None),
        (None, None),
    ],
)
def test_a_box_is_plain_http_on_the_usb_range_and_nothing_else(raw, kept):
    assert usb_url(raw) == kept


def test_a_bad_entry_removes_only_that_box(boxes_file):
    boxes_file.write_text(json.dumps({"boxes": {
        "tiiny": {"url": BOX_URL, "host": "openai.api.tiiny"},
        "lan": {"url": "http://192.168.1.50"},
        "Bad Name": {"url": BOX_URL},
        "hosty": {"url": BOX_URL, "host": "evil host\r\nx: y"},
    }}))  # fmt: skip
    assert list(read_boxes()) == ["tiiny"]
    assert read_boxes()["tiiny"].host == "openai.api.tiiny"
    boxes_file.write_text("not json")
    assert read_boxes() == {}


def test_box_target_keeps_a_slash_in_the_model():
    assert box_target("box/tiiny/Qwen/Qwen3-8B") == ("tiiny", "Qwen/Qwen3-8B")
    assert box_target("shared/friend/x") is None and box_target("box/") is None


# -- the owner's chat ----------------------------------------------------------


async def test_a_box_model_goes_to_the_box_with_its_key_and_its_own_name(
    owner, tiiny, llama, box_on
):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(), headers=OWNER))
    assert response.status_code == 200 and b"hi" in response.content
    (sent,) = [r for r in tiiny.seen if r.url.path == CHAT]
    assert json.loads(sent.content)["model"] == QWEN
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert LLAMA_KEY.encode() not in b"".join(f"{k}{v}".encode() for k, v in sent.headers.items())
    assert llama.chats == []
    # Local: no egress row, nothing redacted out of the body.
    assert owner.state.ledger.egress_entries() == []


@pytest.mark.parametrize(
    ("asked", "sent_thinking"), [({}, False), ({"enable_thinking": True}, True)]
)
async def test_the_box_thinks_only_when_the_caller_asks(owner, tiiny, box_on, asked, sent_thinking):
    # The box's server thinks unless told not to; a Qwen3.6 greeting ran 4000 tokens there with
    # no answer (2026-11-08). Off, as on this box's own model (D.22), unless the caller names it.
    tiiny.run(QWEN)
    body = box_chat(chat_template_kwargs={**asked, "top_k": 20})
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=body, headers=OWNER))
    assert response.status_code == 200
    (sent,) = [r for r in tiiny.seen if r.url.path == CHAT]
    kwargs = json.loads(sent.content)["chat_template_kwargs"]
    assert kwargs == {"enable_thinking": sent_thinking, "top_k": 20}


async def test_a_host_header_goes_with_the_box_that_names_one(owner, tiiny, box_on):
    box_on(host="openai.api.tiiny")
    tiiny.run(QWEN)
    async with talk(owner) as c:
        await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert {r.headers["host"] for r in tiiny.seen} == {"openai.api.tiiny"}


async def test_privacy_mode_lets_the_box_through(config, llama, tiiny, box_on):
    private = create_app(
        replace(config, upstream="http://127.0.0.1:18703", cloud=CloudConfig(),
                privacy=Privacy(local_only=True)),
        httpx.AsyncClient(transport=Net(llama, tiiny)),
    )
    tiiny.run(QWEN)
    async with talk(private) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("setup", "status", "code"),
    [
        ("busy", 503, "box_busy"),
        ("locked", 503, "box_locked"),
        ("no_key", 503, "box_key"),
        ("wrong_key", 503, "box_key"),
        ("unknown", 404, "box_unknown"),
        ("unplugged", 502, "box_unreachable"),
    ],
)
async def test_each_way_a_box_fails_says_what_to_do(
    owner, tiiny, box_on, tmp_path, boxes_file, setup, status, code
):
    tiiny.run(QWEN)
    model = QWEN
    if setup == "busy":
        tiiny.busy = True
    elif setup == "locked":
        tiiny.locked = True
    elif setup == "no_key":
        (tmp_path / "credentials" / "box-tiiny").unlink()
    elif setup == "wrong_key":
        (tmp_path / "credentials" / "box-tiiny").write_text("stale")
    elif setup == "unknown":
        boxes_file.write_text(json.dumps({"boxes": {}}))
    elif setup == "unplugged":
        box_on(url="http://172.16.9.9")
        (tmp_path / "credentials" / "box-tiiny").write_text(KEY)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(model=model), headers=OWNER))
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


async def test_an_owner_request_on_the_box_holds_a_guest_on_the_box(
    owner, door, tiiny, box_on, sharing_file
):
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"]}))
    tiiny.run(QWEN)
    async with talk(owner) as o, talk(door) as g:
        first = asyncio.ensure_future(o.post(CHAT, json=box_chat("slow"), headers=OWNER))
        await asyncio.sleep(0.05)
        guest = asyncio.ensure_future(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
        await asyncio.sleep(0.1)
        assert not guest.done()
        tiiny.go.set()
        assert (await within(first)).status_code == 200
        assert (await within(guest)).status_code == 200
    assert owner.state.gate._owners == 0 and owner.state.boxes.gate("tiiny")._owners == 0



async def test_an_owner_request_holds_the_box_before_its_own_work_ends(
    owner, door, tiiny, box_on, sharing_file, monkeypatch
):
    """The owner's request holds a guest back from the moment it names a box model, not only
    once it reaches the box: its memory and prompt work took over a second live, and a guest
    asking meanwhile went first (2026-11-09)."""
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"]}))
    tiiny.run(QWEN)
    working = asyncio.Event()
    lane_chat = boxes.BoxLane.chat

    async def slow_work(self, **kw):
        await working.wait()  # the owner's request, still before the box lane
        return await lane_chat(self, **kw)

    monkeypatch.setattr(boxes.BoxLane, "chat", slow_work)
    tiiny.go.set()
    async with talk(owner) as o, talk(door) as g:
        first = asyncio.ensure_future(o.post(CHAT, json=box_chat(), headers=OWNER))
        await asyncio.sleep(0.05)
        guest = asyncio.ensure_future(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
        await asyncio.sleep(0.1)
        assert not guest.done()
        working.set()
        assert (await within(first)).status_code == 200
        assert (await within(guest)).status_code == 200
    assert owner.state.boxes.gate("tiiny")._owners == 0


# -- the menu's list and loading ---------------------------------------------


async def test_the_menu_lists_installed_chat_models_and_marks_the_running_one(
    owner, tiiny, box_on
):
    async with talk(owner) as c:
        listed = (await within(c.get("/v1/models", params={"shared": "only"},
                                     headers=OWNER))).json()["data"]  # fmt: skip
    assert listed, "the box listed nothing"
    assert {m["id"]: m["pronis_box"]["loaded"] for m in listed} == {
        f"box/tiiny/{QWEN}": False,
        "box/tiiny/Ornith-1.0-35B": True,
    }


async def test_the_boxes_list_asks_the_boxes_alone(owner, tiiny, box_on, remotes_file):
    # The cockpit's GPU dot polls this every 30 s; a friend's box is asked only when a menu opens.
    remotes_file.write_text(json.dumps({"remotes": {"friend": {"url": "https://friend.tail0.ts.net:18710"}}}))
    async with talk(owner) as c:
        menu = (await within(c.get("/v1/models", params={"shared": "only"},
                                   headers=OWNER))).json()["data"]  # fmt: skip
        boxes = (await within(c.get("/v1/models", params={"shared": "boxes"},
                                    headers=OWNER))).json()["data"]  # fmt: skip
    assert any(m["id"].startswith("shared/friend") for m in menu), "the friend was never listed"
    assert {m["id"] for m in boxes} == {f"box/tiiny/{QWEN}", "box/tiiny/Ornith-1.0-35B"}


async def test_the_installed_list_adds_the_models_that_do_not_chat(owner, tiiny, box_on):
    # The model panel removes a speech or image model too; every list that routes a chat
    # keeps leaving it out, and each row says whether it chats, its type and its size.
    tiiny.installed[0]["total_size"] = 17_000_000_000
    async with talk(owner) as c:
        boxes = (await within(c.get("/v1/models", params={"shared": "boxes"},
                                    headers=OWNER))).json()["data"]  # fmt: skip
        every = (await within(c.get("/v1/models", params={"shared": "installed"},
                                    headers=OWNER))).json()["data"]  # fmt: skip
    assert every, "the installed list was empty"
    assert "box/tiiny/Qwen-Image" not in {m["id"] for m in boxes}
    rows = {m["id"]: m["pronis_box"] for m in every}
    assert set(rows) == {f"box/tiiny/{QWEN}", "box/tiiny/Ornith-1.0-35B", "box/tiiny/Qwen-Image"}
    assert {i: (r["chat"], r.get("type")) for i, r in rows.items()} == {
        f"box/tiiny/{QWEN}": (True, "main"), "box/tiiny/Ornith-1.0-35B": (True, "main"),
        "box/tiiny/Qwen-Image": (False, "image")}
    assert rows[f"box/tiiny/{QWEN}"]["size_bytes"] == 17_000_000_000
    assert "size_bytes" not in rows["box/tiiny/Qwen-Image"]


@pytest.mark.parametrize(
    ("setup", "reason"),
    [("locked", "locked"), ("no_key", "no key"), ("unplugged", "plugged in")],
)
async def test_a_box_that_cannot_list_shows_why(owner, tiiny, box_on, tmp_path, setup, reason):
    if setup == "locked":
        tiiny.locked = True
    elif setup == "no_key":
        (tmp_path / "credentials" / "box-tiiny").unlink()
    else:
        box_on(url="http://172.16.9.9")
    async with talk(owner) as c:
        (entry,) = (await within(c.get("/v1/models", params={"shared": "only"},
                                       headers=OWNER))).json()["data"]  # fmt: skip
    assert entry["id"] == "box/tiiny" and entry["pronis_box"]["available"] is False
    assert reason in entry["pronis_box"]["reason"]


async def test_a_box_answering_502_may_be_starting_up_not_only_locked(owner, tiiny, box_on):
    """A Tiiny answers 502 on every route for its first minutes after power-on too, and
    then serves without a login (seen 2026-11-09): "locked" alone sent the owner to
    `tiiny login` for nothing."""
    tiiny.run(QWEN)
    tiiny.locked = True
    async with talk(owner) as c:
        refused = await within(c.post(CHAT, json=box_chat(), headers=OWNER))
        (entry,) = (await within(c.get("/v1/models", params={"shared": "boxes"},
                                       headers=OWNER))).json()["data"]  # fmt: skip
    for said in (refused.json()["error"]["message"], entry["pronis_box"]["reason"]):
        assert "starting up" in said and "tiiny login" in said


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(boxes, "LOAD_POLL_S", 0.0)


@pytest.mark.parametrize("verb", ["launch", "start"])
async def test_loading_stops_the_other_chat_model_and_proves_the_new_one(
    owner, tiiny, box_on, quick, verb
):
    tiiny.launch_verb = verb
    tiiny.starts_after = 2
    async with talk(owner) as c:
        response = await within(c.post("/v1/boxes/tiiny/load", json={"model": QWEN},
                                       headers=COCKPIT))  # fmt: skip
    assert response.status_code == 200, response.text
    assert response.json() == {"box": "tiiny", "loaded": QWEN}
    # The other chat model is stopped; the image model the owner runs beside it is not.
    assert [r["model_id"] for r in tiiny.running] == ["Qwen-Image", QWEN]
    assert any(r.url.raw_path.endswith(b"/Qwen%2FQwen3-8B/" + verb.encode()) for r in tiiny.seen)


async def test_a_load_of_a_model_the_box_does_not_have_stops_nothing(owner, tiiny, box_on, quick):
    # 2026-12-12: a model deleted from the box was still asked for; the running one was stopped
    # first and the box was left with no chat model.
    before = list(tiiny.running)
    async with talk(owner) as c:
        response = await within(c.post("/v1/boxes/tiiny/load", json={"model": "Qwen/Gone-35B"},
                                       headers=COCKPIT))  # fmt: skip
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "model_not_installed"
    assert tiiny.running == before
    assert not [r for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch", "/start"))]


async def test_a_load_that_never_runs_says_it_may_not_fit(
    owner, tiiny, box_on, quick, monkeypatch
):
    monkeypatch.setattr(boxes, "LOAD_SECONDS", 0.05)
    tiiny.starts_after = 10**6  # the NPU had no room: started, then never answers
    async with talk(owner) as c:
        response = await within(c.post("/v1/boxes/tiiny/load", json={"model": QWEN},
                                       headers=COCKPIT))  # fmt: skip
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "box_load_timeout"


@pytest.mark.parametrize(
    ("headers", "status"),
    [({}, 401), ({"authorization": "Bearer wrong"}, 401), (OWNER, 403)],
)
async def test_only_the_cockpit_may_load(owner, tiiny, box_on, headers, status):
    async with talk(owner) as c:
        response = await within(c.post("/v1/boxes/tiiny/load", json={"model": QWEN},
                                       headers=headers))  # fmt: skip
    assert response.status_code == status
    assert not any("/launch" in r.url.path for r in tiiny.seen)


# -- the guest door ------------------------------------------------------------


@pytest.fixture
def lent(sharing_file, box_on, tiiny):
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"]}))
    tiiny.run(QWEN)


async def test_the_door_lists_the_box_models_first_then_this_cards(door, lent):
    # The guest app picks the first listed model when none is set, so a lent box answers
    # by default and the card is the fallback (owner, 2026-11-10).
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert [m["id"] for m in listed] == ["Ornith-1.0-35B", "Qwen3-8B", "model-a"]


async def test_each_listed_model_says_how_much_it_can_read_when_its_server_says(door, lent, llama):
    # The guest app sizes its reading of long documents by this (W5-7): the box's own
    # `context_window`, the card's window from llama-server's /props, nothing when unknown.
    llama.n_ctx = 32768
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    windows = {m["id"]: m.get("context_length") for m in listed}
    assert windows == {"model-a": 32768, "Ornith-1.0-35B": 131072, "Qwen3-8B": None}


async def test_a_box_the_owner_does_not_lend_is_not_listed(door, box_on, tiiny, sharing_file):
    sharing_file.write_text(json.dumps(SHARING))
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert [m["id"] for m in listed] == ["model-a"]


async def test_a_guest_naming_the_box_model_gets_it_from_the_box(door, lent, tiiny, llama):
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
    assert response.status_code == 200 and b"hi" in response.content
    (sent,) = [r for r in tiiny.seen if r.url.path == CHAT]
    assert json.loads(sent.content)["model"] == QWEN
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert "tailscale-user-login" not in sent.headers
    assert json.loads(sent.content)["chat_template_kwargs"] == {"enable_thinking": False}
    assert llama.chats == []


async def test_a_game_on_the_card_does_not_hold_back_the_box(door, lent, monkeypatch):
    monkeypatch.setattr("context.guests.gpu_users", lambda **_: ["game"])
    async with talk(door) as g:
        on_box = await within(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
        on_card = await within(g.post(CHAT, json=chat(model="model-a"), headers=LOGIN))
    assert on_box.status_code == 200
    assert on_card.json()["error"]["code"] == "owner_busy"


async def test_a_placeholder_gets_the_box_model_when_the_card_lends_none(
    door, lent, sharing_file, llama
):
    sharing_file.write_text(json.dumps({**SHARING, "models": [], "boxes": ["tiiny"]}))
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(), headers=LOGIN))
    assert response.status_code == 200 and llama.chats == []


async def test_a_busy_box_is_owner_busy_to_a_guest(door, lent, tiiny):
    tiiny.busy = True
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B"), headers=LOGIN))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "owner_busy"


async def test_an_unplugged_box_lends_nothing_and_the_card_still_answers(
    door, lent, box_on, llama
):
    box_on(url="http://172.16.9.9")
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
        response = await within(g.post(CHAT, json=chat(), headers=LOGIN))
    assert [m["id"] for m in listed] == ["model-a"]
    assert response.status_code == 200 and len(llama.chats) == 1


# -- an idle box: the chat model it last ran stays listed and a guest's turn starts it ----


def idle(tiiny) -> None:
    tiiny.running = [r for r in tiiny.running if r["type"] != "main"]


async def test_an_idle_box_still_lists_the_model_it_last_ran_and_how_much_it_reads(
    door, lent, tiiny
):
    async with talk(door) as g:
        await within(g.get("/v1/models", headers=LOGIN))  # the box runs Ornith: remembered
        idle(tiiny)
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert [(m["id"], m.get("context_length")) for m in listed] == [
        ("Ornith-1.0-35B", 131072), ("model-a", None)]
    assert json.loads(boxes.last_path().read_text()) == {
        "tiiny": {"model": "Ornith-1.0-35B", "window": 131072}}


async def test_a_guest_asking_for_the_idle_box_model_starts_it_then_gets_the_answer(
    door, lent, tiiny, llama, quick
):
    async with talk(door) as g:
        await within(g.get("/v1/models", headers=LOGIN))
        idle(tiiny)
        response = await within(g.post(CHAT, json=chat(model="Ornith-1.0-35B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    assert response.json()["model"] == "Ornith-1.0-35B"
    assert any(r.url.path.endswith("/Ornith-1.0-35B/launch") for r in tiiny.seen)
    assert llama.chats == []


async def test_a_placeholder_wakes_the_idle_box_before_the_card(door, lent, tiiny, llama, quick):
    async with talk(door) as g:
        await within(g.get("/v1/models", headers=LOGIN))
        idle(tiiny)
        response = await within(g.post(CHAT, json=chat(stream=False), headers=LOGIN))
    assert response.json()["model"] == "Ornith-1.0-35B"
    assert llama.chats == []


async def test_waking_never_stops_a_model_the_owner_started_meanwhile(owner, lent, tiiny):
    """The door listed the idle box's last model; before the guest's turn the owner ran
    another there. The guest is told, and the owner's model keeps running."""
    lane, box = owner.state.boxes, read_boxes()["tiiny"]
    refused = await lane.wake(box, "Ornith-1.0-35B")  # running already: nothing to do
    assert refused is None
    tiiny.running = [r for r in tiiny.running if r["model_id"] != "Ornith-1.0-35B"]
    refused = await lane.wake(box, "Ornith-1.0-35B")
    assert refused is not None and refused.status_code == 503
    assert [r for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))] == []
    assert QWEN in [r["model_id"] for r in tiiny.running]


async def test_an_owner_request_to_an_idle_box_starts_the_model_then_gets_the_answer(
    owner, tiiny, box_on, quick
):
    """After a power-on the Tiiny runs no chat model: the owner's request answered 404 "is
    not loaded" while a guest's started it (2026-11-11). The owner's starts it too."""
    idle(tiiny)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert response.status_code == 200, response.text
    assert QWEN in [r["model_id"] for r in tiiny.running]
    assert any(r.url.raw_path.endswith(b"/Qwen%2FQwen3-8B/launch") for r in tiiny.seen)


async def test_a_corrupt_last_model_file_lends_nothing_idle_and_the_door_still_lists(
    door, lent, tiiny
):
    boxes.last_path().write_text("{not json")
    idle(tiiny)
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert [m["id"] for m in listed] == ["model-a"]


# -- a guest's placeholder name: the lent box's chat model first, this card as the fallback ---


def stream_models(raw: bytes) -> set[str]:
    frames = [f[6:] for f in raw.decode().split("\n\n") if f.startswith("data: {")]
    assert frames
    return {json.loads(f)["model"] for f in frames}


async def test_a_placeholder_gets_the_lent_box_before_a_card_that_also_lends(
    door, lent, tiiny, llama
):
    async with talk(door) as g:
        whole = await within(g.post(CHAT, json=chat(stream=False), headers=LOGIN))
        streamed = await within(g.post(CHAT, json=chat(), headers=LOGIN))
    assert llama.chats == []
    assert len([r for r in tiiny.seen if r.url.path == CHAT]) == 2
    assert whole.json()["model"] == "Ornith-1.0-35B"
    assert stream_models(streamed.content) == {"Ornith-1.0-35B"}


@pytest.mark.parametrize("why", ["nothing runs", "not lent", "unplugged"])
async def test_a_placeholder_falls_back_to_the_card_and_names_its_file(
    door, lent, tiiny, llama, sharing_file, box_on, why
):
    if why == "nothing runs":
        tiiny.running = [r for r in tiiny.running if r["type"] != "main"]
    elif why == "not lent":
        sharing_file.write_text(json.dumps(SHARING))
    else:
        box_on(url="http://172.16.9.9")
    async with talk(door) as g:
        whole = await within(g.post(CHAT, json=chat(stream=False), headers=LOGIN))
        streamed = await within(g.post(CHAT, json=chat(), headers=LOGIN))
    assert [r for r in tiiny.seen if r.url.path == CHAT] == []
    assert len(llama.chats) == 2
    assert whole.json()["model"] == "model-a"
    assert stream_models(streamed.content) == {"model-a"}


async def test_naming_the_cards_model_keeps_the_card_while_a_box_is_lent(door, lent, tiiny, llama):
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="model-a", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.json()["model"] == "model-a"
    assert len(llama.chats) == 1
    assert [r for r in tiiny.seen if r.url.path == CHAT] == []


# -- any-local: whichever local model is loaded, the box's first --------------


async def test_any_local_answers_on_the_model_running_on_the_box(owner, tiiny, llama, box_on):
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=chat(model=boxes.ANY_LOCAL), headers=OWNER))
    assert response.status_code == 200 and b"hi" in response.content
    (sent,) = [r for r in tiiny.seen if r.url.path == CHAT]
    # The running chat model, never the image model running beside it.
    assert json.loads(sent.content)["model"] == "Ornith-1.0-35B"
    assert llama.chats == []


@pytest.mark.parametrize("why", ["nothing runs", "locked", "unplugged", "no key", "no box"])
async def test_any_local_falls_back_to_this_cards_model(
    owner, tiiny, llama, box_on, boxes_file, tmp_path, why
):
    if why == "nothing runs":
        tiiny.running = [r for r in tiiny.running if r["type"] != "main"]
    elif why == "locked":
        tiiny.locked = True
    elif why == "unplugged":
        box_on(url="http://172.16.9.9")
    elif why == "no key":
        (tmp_path / "credentials" / "box-tiiny").unlink()
    else:
        boxes_file.unlink()
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=chat(model=boxes.ANY_LOCAL), headers=OWNER))
    assert response.status_code == 200
    assert len(llama.chats) == 1
    assert [r for r in tiiny.seen if r.url.path == CHAT] == []


async def test_any_local_starts_the_idle_boxs_last_model_rather_than_the_card(
    owner, tiiny, llama, box_on, quick
):
    """After a power-on the box runs nothing; a job on any-local went to the laptop's small
    model. The owner wants the box's model started instead (2026-11-11)."""
    async with talk(owner) as c:
        await within(c.post(CHAT, json=chat(model=boxes.ANY_LOCAL), headers=OWNER))  # seen
        idle(tiiny)
        tiiny.seen.clear()
        response = await within(c.post(CHAT, json=chat(model=boxes.ANY_LOCAL, stream=False),
                                       headers=OWNER))  # fmt: skip
    assert response.status_code == 200, response.text
    assert any(r.url.path.endswith("/Ornith-1.0-35B/launch") for r in tiiny.seen)
    assert "Ornith-1.0-35B" in [r["model_id"] for r in tiiny.running]
    assert len(llama.chats) == 0


# -- several images ------------------------------------------------------------------


def photo(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def photos_chat(*urls: str, text: str = "Which receipt is higher?", **extra) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": text}, *map(photo, urls)]}]


def chats_sent(tiiny: Tiiny) -> list[dict]:
    return [json.loads(r.content) for r in tiiny.seen if r.url.path == CHAT]


def images_in(body: dict) -> int:
    return boxes.image_count(body)


async def test_the_owners_two_photos_go_to_the_box_one_per_request(owner, tiiny, box_on):
    tiiny.run(QWEN)
    body = box_chat(stream=False)
    body["messages"] = photos_chat("data:a", "data:b")
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=body, headers=OWNER))
    assert response.status_code == 200, response.text
    *described, final = chats_sent(tiiny)
    assert [images_in(b) for b in described] == [1, 1]
    assert all("Which receipt is higher?" in b["messages"][0]["content"][0]["text"]
               for b in described)  # fmt: skip
    assert images_in(final) == 0
    texts = [p["text"] for p in final["messages"][0]["content"]]
    assert texts == ["Which receipt is higher?", "[Image 1, described: a photo of data:a]",
                     "[Image 2, described: a photo of data:b]"]  # fmt: skip


async def test_a_guests_two_photos_go_to_the_box_one_per_request(door, lent, tiiny):
    body = chat(model="Qwen3-8B", stream=False)
    body["messages"] = photos_chat("data:a", "data:b")
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=body, headers=LOGIN))
    assert response.status_code == 200, response.text
    assert [images_in(b) for b in chats_sent(tiiny)] == [1, 1, 0]


async def test_one_photo_goes_as_it_is_and_earlier_ones_are_not_read_twice(owner, tiiny, box_on):
    tiiny.run(QWEN)
    one = box_chat(stream=False)
    one["messages"] = photos_chat("data:a")
    async with talk(owner) as c:
        assert (await within(c.post(CHAT, json=one, headers=OWNER))).status_code == 200
        assert [images_in(b) for b in chats_sent(tiiny)] == [1]
        # The next turn resends photo a beside a new one: only the new one is read.
        two = box_chat(stream=False)
        two["messages"] = [*photos_chat("data:a"), {"role": "assistant", "content": "ok"},
                           *photos_chat("data:b", text="And this one?")]  # fmt: skip
        assert (await within(c.post(CHAT, json=two, headers=OWNER))).status_code == 200
        two_again = await within(c.post(CHAT, json=two, headers=OWNER))
    assert two_again.status_code == 200
    assert [images_in(b) for b in chats_sent(tiiny)] == [1, 1, 1, 0, 0]


async def test_a_photo_the_box_cannot_read_ends_the_request_and_frees_the_box(
    owner, tiiny, box_on
):
    tiiny.run(QWEN)
    tiiny.busy = True
    body = box_chat(stream=False)
    body["messages"] = photos_chat("data:a", "data:b")
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=body, headers=OWNER))
    assert response.status_code == 503 and response.json()["error"]["code"] == "box_busy"
    assert len(chats_sent(tiiny)) == 1
    assert owner.state.boxes.gate("tiiny")._owners == 0


BACKGROUND = {**OWNER, "x-pronis-priority": "background"}


async def test_a_background_request_on_the_box_answers_with_nothing_ahead(owner, tiiny, box_on):
    """The proxy's early owner mark is not taken for it: it would wait behind itself."""
    tiiny.run(QWEN)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(), headers=BACKGROUND))
    assert response.status_code == 200
    assert owner.state.boxes.gate("tiiny")._owners == 0


async def test_a_background_request_waits_for_the_owners_request_on_the_box(
    owner, tiiny, box_on
):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        first = asyncio.ensure_future(c.post(CHAT, json=box_chat("slow"), headers=OWNER))
        await asyncio.sleep(0.05)
        later = asyncio.ensure_future(c.post(CHAT, json=box_chat(), headers=BACKGROUND))
        await asyncio.sleep(0.1)
        assert not later.done()
        assert len([r for r in tiiny.seen if r.url.path.endswith("/chat/completions")]) == 1
        tiiny.go.set()
        assert (await within(first)).status_code == 200
        assert (await within(later)).status_code == 200


async def test_the_plain_list_answers_any_local_while_this_box_runs_no_model(
    owner, llama, tiiny, box_on, monkeypatch
):
    # The engine's health probe is this list; with this box's llama-server switched off and a
    # box plugged in, `any-local` still answers there, so the engine must still start (2026-11-12).
    async def down(_request):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(llama, "handle_async_request", down)
    async with talk(owner) as c:
        answer = await within(c.get("/v1/models", headers=OWNER))
        stranger = await within(c.get("/v1/models"))
    assert answer.status_code == 200
    assert [m["id"] for m in answer.json()["data"]] == ["any-local"]
    assert stranger.status_code == 401


async def test_the_plain_list_names_any_local_beside_the_card(owner, llama):
    # The engine keeps its configured model only if this list names it; with `hai-local` alone
    # it served that, and the owner's Tiiny on his other box never answered (2026-11-14).
    async with talk(owner) as c:
        answer = await within(c.get("/v1/models", headers=OWNER))
    ids = [m["id"] for m in answer.json()["data"]]
    assert answer.status_code == 200
    assert len(ids) >= 2 and ids[-1] == "any-local" and ids.count("any-local") == 1


@pytest.mark.parametrize("lender", ["own", "remote"])
async def test_the_plain_list_answers_while_another_box_lends_a_model(
    owner, llama, monkeypatch, tailnet_status, remotes_file, lender
):
    # This box's llama-server off and no box plugged in, but the owner's other box (`shared/hai/
    # local`) answered: the engine's 503 held every message in its page as "waiting" (2026-12-11).
    async def down(_request):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(llama, "handle_async_request", down)
    if lender == "own":
        tailnet_status.update({"Self": {"DNSName": "lap.tail1234.ts.net.", "UserID": 1},
                               "Peer": {"a": {"DNSName": "hai.tail1234.ts.net.", "UserID": 1,
                                              "Online": True}}})  # fmt: skip
    else:
        remotes_file.write_text(json.dumps({"remotes": {"friend": {"url": "https://friend.tail0.ts.net:18710"}}}))
    async with talk(owner) as c:
        answer = await within(c.get("/v1/models", headers=OWNER))
        stranger = await within(c.get("/v1/models"))
    assert answer.status_code == 200
    assert [m["id"] for m in answer.json()["data"]] == ["any-local"]
    assert stranger.status_code == 401


async def test_the_plain_list_stays_an_error_with_no_box_to_answer(owner, llama, monkeypatch):
    async def down(_request):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(llama, "handle_async_request", down)
    async with talk(owner) as c:
        answer = await within(c.get("/v1/models", headers=OWNER))
    assert answer.status_code >= 500


async def test_any_local_with_no_box_and_no_card_says_so(owner, tiiny, llama, box_on, monkeypatch):
    # The Tiiny dropped off USB with this box's llama-server switched off (2026-11-12): 2170
    # chats came back "upstream http://127.0.0.1:... unreachable", naming a port, not the cause.
    async def down(_request):
        raise httpx.ConnectError("connection refused")

    box_on(url="http://172.16.9.9")
    monkeypatch.setattr(llama, "handle_async_request", down)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=chat(model=boxes.ANY_LOCAL), headers=OWNER))
        named = await within(c.post(CHAT, json=chat(model="some-gguf"), headers=OWNER))
    assert response.status_code == 502
    message = response.json()["error"]["message"]
    assert message.startswith("no local model answers: no AI box is reachable")
    assert "this computer's own model is not running" in message
    assert named.json()["error"]["message"].startswith("upstream ")


def _grep_tool() -> dict:
    return {"type": "function", "function": {
        "name": "grep", "description": "Search files.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}}}}


def _long_history_after_a_grep(model: str) -> dict:
    # ~6000 tokens: past half of this card's 8192 window, a sliver of the box's 131072.
    return {"model": model, "tools": [_grep_tool()], "messages": [
        {"role": "user", "content": "find it " + "word " * 24000},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
         "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "nothing"},
        {"role": "user", "content": "again"}]}


@pytest.mark.parametrize("model", [boxes.ANY_LOCAL, "box/tiiny/Ornith-1.0-35B"])
async def test_a_chat_bound_for_a_box_keeps_its_tool_schemas_within_the_boxs_window(
    owner, tiiny, llama, box_on, boxes_file, tmp_path, model
):
    # 2026-11-12: with this box's llama-server off, compaction measured every Tiiny request
    # against the card's fallback window (8192), so a 16k-token lane step on a 131072-token
    # Qwen lost grep's and read's parameters and the model called them with no arguments.
    (tmp_path / "box-last.json").write_text(
        json.dumps({"tiiny": {"model": "Ornith-1.0-35B", "window": 131072}}))
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=_long_history_after_a_grep(model), headers=OWNER))
    assert response.status_code == 200
    sent = [json.loads(r.content) for r in tiiny.seen if r.url.path == CHAT]
    assert len(sent) == 1
    grep = sent[0]["tools"][0]["function"]
    assert grep["parameters"]["properties"] == {"pattern": {"type": "string"}}


async def test_the_window_a_model_name_reaches_is_the_boxs_and_never_wakes_llama(
    owner, llama, box_on, boxes_file, tmp_path, config
):
    # The coding lane's ctx runner sizes the files it shows by this (background/coder.py).
    (tmp_path / "box-last.json").write_text(
        json.dumps({"tiiny": {"model": "Ornith-1.0-35B", "window": 131072}}))
    llama.file = None  # so a `/props` probe would land in `probed`
    async with talk(owner) as c:
        stranger = await c.get("/v1/window", params={"model": boxes.ANY_LOCAL})
        found = {m: (await c.get("/v1/window", params={"model": m}, headers=OWNER)).json()
                 for m in (boxes.ANY_LOCAL, "box/tiiny/Ornith-1.0-35B", "some-gguf")}
    assert stranger.status_code == 401
    assert found[boxes.ANY_LOCAL]["window"] == 131072 == found["box/tiiny/Ornith-1.0-35B"]["window"]
    assert found["some-gguf"] == {"model": "some-gguf", "window": config.window_tokens,
                                  "source": "configured"}
    assert "/props" not in llama.probed and llama.listed == 0


async def test_a_long_chat_for_this_card_still_compacts_its_tool_schemas(owner, llama, boxes_file):
    async with talk(owner) as c:
        long_chat = _long_history_after_a_grep("some-gguf")
        long_chat["tools"][0]["function"]["description"] = "Search files.\nMore detail."
        response = await within(c.post(CHAT, json=long_chat, headers=OWNER))
    assert response.status_code == 200
    grep = json.loads(llama.chats[-1].content)["tools"][0]["function"]
    assert grep["description"] == "Search files."
    assert grep["parameters"]["properties"] == {"pattern": {"type": "string"}}


# -- a picture goes where it can be read -------------------------------------------------


async def test_a_picture_goes_to_the_lent_box_whatever_model_it_names(door, lent, tiiny, llama):
    body = chat(model="model-a", stream=False)  # the card's own, text-only model
    body["messages"] = photos_chat("data:a")
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=body, headers=LOGIN))
    assert response.status_code == 200, response.text
    assert [images_in(b) for b in chats_sent(tiiny)] == [1]
    assert llama.chats == []


async def test_a_picture_with_no_lent_box_is_no_vision_and_never_reaches_the_card(
    door, tiiny, llama, sharing_file
):
    sharing_file.write_text(json.dumps(SHARING))  # no box lent
    body = chat(model="model-a", stream=False)
    body["messages"] = photos_chat("data:a")
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=body, headers=LOGIN))
    assert response.status_code == 400
    assert response.json()["error"] == {"message": "this model cannot read pictures",
                                        "type": "no_vision", "code": "no_vision"}  # fmt: skip
    assert llama.chats == [] and chats_sent(tiiny) == []


async def test_the_owner_may_say_the_card_reads_pictures(door, llama, sharing_file):
    sharing_file.write_text(json.dumps({**SHARING, "card_reads_images": True}))
    body = chat(model="model-a", stream=False)
    body["messages"] = photos_chat("data:a")
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=body, headers=LOGIN))
    assert response.status_code == 200 and len(llama.chats) == 1


@pytest.fixture
def picker(sharing_file, box_on, tiiny):
    """The friend may pick any installed model; the box runs Ornith and an image model."""
    guests = {"friend@github": {"daily_tokens": None, "pick_models": True}}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests}))


def owner_away(app, seconds: float = 3600.0) -> None:
    app.state.boxes._started -= seconds


async def test_a_picker_is_offered_every_installed_chat_model_others_only_the_loaded(
    door, picker, tiiny, sharing_file
):
    async with talk(door) as g:
        answer = await within(g.get("/v1/models", headers=LOGIN))
        listed = [m["id"] for m in answer.json()["data"]]
    assert listed[:2] == ["Ornith-1.0-35B", "Qwen3-8B"] and "Qwen-Image" not in listed
    guests = {"friend@github": {"daily_tokens": None}}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests}))
    async with talk(door) as g:
        answer = await within(g.get("/v1/models", headers=LOGIN))
        listed = [m["id"] for m in answer.json()["data"]]
    assert "Qwen3-8B" not in listed


UNCENSORED = "Qwen4-35B-A3B-Uncensored"


async def test_an_uncensored_model_is_never_lent_loaded_or_installed(
    door, picker, tiiny, llama, sharing_file
):
    # Owner, 2026-12-19: guests should not get the uncensored model.
    tiiny.installed.append({"id": UNCENSORED, "type": "main", "context_window": 262144})
    tiiny.run(UNCENSORED)
    async with talk(door) as g:
        answer = await within(g.get("/v1/models", headers=LOGIN))
        listed = [m["id"] for m in answer.json()["data"]]
        assert listed and "Ornith-1.0-35B" in listed
        assert not any("uncensored" in m.lower() for m in listed)
        body = chat(model=UNCENSORED, stream=False)
        response = await within(g.post(CHAT, json=body, headers=LOGIN))
    assert response.status_code == 200
    assert not any(json.loads(r.content or b"{}").get("model") == UNCENSORED
                   for r in tiiny.seen if r.url.path.endswith("/chat/completions"))


async def test_the_owner_may_lend_uncensored_models(door, picker, tiiny, sharing_file):
    tiiny.run(UNCENSORED)
    guests = {"friend@github": {"daily_tokens": None, "pick_models": True}}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests,
                                        "withheld_models": []}))
    async with talk(door) as g:
        answer = await within(g.get("/v1/models", headers=LOGIN))
        listed = [m["id"] for m in answer.json()["data"]]
    assert UNCENSORED in listed


async def test_a_picker_is_told_how_much_a_model_not_yet_loaded_can_read(door, picker):
    # The catalogue lists each installed model's `context_window`; without it the guest app
    # read a 256k-token model by the small fixed sections (owner, 2026-11-21).
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    windows = {m["id"]: m.get("context_length") for m in listed}
    assert windows["Ornith-1.0-35B"] == 131072 and windows["Qwen3-8B"] == 262144


async def test_a_picker_swaps_an_idle_box_and_the_owner_gets_his_models_back(
    owner, door, picker, tiiny, quick, caplog
):
    owner_away(owner)
    caplog.set_level(logging.INFO, logger="context.boxes")
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    # The box keeps no history of who changed its model: the log is the only record.
    assert f"tiiny: stopping Ornith-1.0-35B to run {QWEN}" in caplog.messages
    assert f"tiiny: starting {QWEN}" in caplog.messages
    assert [r["model_id"] for r in tiiny.running] == ["Qwen-Image", QWEN]
    saved = json.loads(boxes.swap_path().read_text())
    assert [r["id"] for r in saved["tiiny"]["before"]] == ["Ornith-1.0-35B", "Qwen-Image"]
    tiiny.running = [r for r in tiiny.running if r["model_id"] != "Qwen-Image"]  # evicted
    async with talk(owner) as c:
        mine = await within(c.post(CHAT, json=box_chat(model="Ornith-1.0-35B", stream=False),
                                   headers=OWNER))  # fmt: skip
    assert mine.status_code == 200, mine.text
    assert sorted(r["model_id"] for r in tiiny.running) == ["Ornith-1.0-35B", "Qwen-Image"]
    assert json.loads(boxes.swap_path().read_text()) == {}


def box_swaps(tiiny) -> list[str]:
    return [r.url.path for r in tiiny.seen if r.url.path.endswith(("/stop", "/launch"))]


async def test_a_picker_gets_the_loaded_model_while_the_owner_uses_the_box(
    owner, door, picker, tiiny
):
    # Owner, 2026-12-29: a friend who may have the loaded model gets it, not "owner_busy".
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    assert response.json()["model"] == "Ornith-1.0-35B"  # and is told which one answered
    assert box_swaps(tiiny) == []


async def read_stream(client, **extra) -> bytes:
    body = chat(model="Qwen3-8B", stream=True)
    async with client.stream("POST", CHAT, json=body, headers={**LOGIN, **extra}) as r:
        assert r.status_code == 200
        return b"".join([chunk async for chunk in r.aiter_bytes()])


@pytest.mark.parametrize("who", ["fixed", "strict"])
async def test_a_friend_waits_in_line_for_the_swap_until_the_owner_left_the_box(
    owner, door, fixed, tiiny, quick, monkeypatch, sharing_file, who
):
    monkeypatch.setattr(gate, "SWAP_POLL_S", 0.02)
    monkeypatch.setattr("context.guests.QUEUED_EVERY_S", 0.02)
    extra = {}
    if who == "strict":
        guests = {"friend@github": {"daily_tokens": None, "pick_models": True}}
        sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests}))
        extra = {"x-pronis-model-strict": "1"}
    async with talk(door) as g:
        asked = asyncio.create_task(read_stream(g, **extra))
        await asyncio.sleep(0.2)
        assert not asked.done() and box_swaps(tiiny) == []
        lane = owner.state.boxes.gate("tiiny")
        release, _ = await within(lane.background_start())  # a job does not wait behind it
        release()
        await within(lane.hold(None))
        owner_away(owner)
        body = await within(asked)
    assert b'"owner_requests": 1' in body and b": queued 1" in body  # the app says why
    assert b"owner_busy" not in body and b"[DONE]" in body
    assert [r["model_id"] for r in tiiny.running] == ["Qwen-Image", QWEN]


async def test_a_waiting_friend_is_answered_once_the_model_is_back_by_itself(
    owner, door, fixed, tiiny, quick, monkeypatch
):
    monkeypatch.setattr(gate, "SWAP_POLL_S", 0.02)
    async with talk(door) as g:
        asked = asyncio.create_task(read_stream(g))
        await asyncio.sleep(0.2)
        assert not asked.done()
        tiiny.run(QWEN)
        await owner.state.boxes.loaded(read_boxes()["tiiny"])  # as `restore` ends
        seen = len(box_swaps(tiiny))
        body = await within(asked)
    assert b"owner_busy" not in body and b"[DONE]" in body
    assert len(box_swaps(tiiny)) == seen


THREE = [{**LOGIN, "tailscale-user-login": f"{who}@github"} for who in ("ana", "ben", "cat")]


def three_pickers(sharing_file, **extra) -> None:
    guests = {f"{w}@github": {"daily_tokens": None, "pick_models": True}
              for w in ("ana", "ben", "cat")}  # fmt: skip
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests, **extra}))


async def ask(client, who: dict, model: str, **extra) -> bytes:
    body = chat(model=model, stream=True)
    async with client.stream("POST", CHAT, json=body, headers={**who, **extra}) as r:
        return b"".join([chunk async for chunk in r.aiter_bytes()])


async def test_three_friends_wanting_different_models_and_a_picture_all_get_them(
    owner, door, box_on, tiiny, quick, monkeypatch, sharing_file
):
    three_pickers(sharing_file, images=True)
    monkeypatch.setattr(gate, "SWAP_POLL_S", 0.02)
    monkeypatch.setattr("context.guests.QUEUED_EVERY_S", 0.02)
    owner_away(owner)
    lane = owner.state.boxes.gate("tiiny")
    drawn = []

    async def draw(self, name, model, person, send, front=False, start_s=0):
        drawn.append(lane.snapshot()["running"])
        return Response(b"\x89PNG\r\n\x1a\n")

    monkeypatch.setattr(boxes.BoxLane, "_voice", draw)
    first = await lane.admit_guest("eve")  # someone is being answered: all three line up
    async with talk(door) as g:
        ana = asyncio.create_task(ask(g, THREE[0], "Qwen3-8B"))
        ben = asyncio.create_task(ask(g, THREE[1], "Ornith-1.0-35B"))
        cat = asyncio.create_task(g.post("/v1/images/generations", headers=THREE[2],
                                         json={"prompt": "a robot"}))  # fmt: skip
        await asyncio.sleep(0.1)
        assert len(lane.snapshot()["waiting"]) == 3
        lane.release_guest(first)
        said = [await within(ana), await within(ben)]
        picture = await within(cat)
    for body in said:
        assert b": queued" in body and b'"content":"hi"' in body and b'"error"' not in body
    asked = [json.loads(r.content)["model"] for r in tiiny.seen if r.url.path == CHAT]
    assert QWEN in asked and any("Ornith" in m for m in asked)  # each one his own model
    assert picture.status_code == 200, picture.text
    assert drawn == ["cat@github"]
    assert lane.snapshot()["running"] is None and lane.snapshot()["waiting"] == []


@pytest.mark.parametrize("strict", [False, True])
async def test_the_owner_coming_back_while_a_friend_waits_never_costs_him_his_answer(
    owner, door, box_on, tiiny, quick, monkeypatch, sharing_file, strict
):
    # The box was free to swap when he asked; by his turn the owner uses it again.
    three_pickers(sharing_file)
    monkeypatch.setattr(gate, "SWAP_POLL_S", 0.02)
    monkeypatch.setattr("context.guests.QUEUED_EVERY_S", 0.02)
    owner_away(owner)
    lane = owner.state.boxes
    first = await lane.gate("tiiny").admit_guest("eve")
    extra = {"x-pronis-model-strict": "1"} if strict else {}
    async with talk(door) as g:
        ana = asyncio.create_task(ask(g, THREE[0], "Qwen3-8B", **extra))
        await asyncio.sleep(0.1)
        owner_away(owner, -3600)
        lane.gate("tiiny").release_guest(first)
        if strict:
            await asyncio.sleep(0.2)
            assert not ana.done() and box_swaps(tiiny) == []
            owner_away(owner)
        body = await within(ana)
    assert b"owner_busy" not in body and b'"content":"hi"' in body
    assert bool(box_swaps(tiiny)) is strict  # the loaded model answered, or he waited for his


async def test_the_owner_coming_back_at_the_very_turn_sends_the_friend_back_in_line(
    owner, door, box_on, tiiny, quick, monkeypatch, sharing_file
):
    three_pickers(sharing_file)
    monkeypatch.setattr(gate, "SWAP_POLL_S", 0.02)
    monkeypatch.setattr("context.guests.QUEUED_EVERY_S", 0.02)
    owner_away(owner)
    real, calls = boxes.BoxLane.wake, []

    async def wake(self, box, model, swap=None):
        calls.append(model)
        if len(calls) == 1:
            owner_away(owner, -3600)  # between the look at the box and the swap
        return await real(self, box, model, swap)

    monkeypatch.setattr(boxes.BoxLane, "wake", wake)
    async with talk(door) as g:
        body = await within(ask(g, THREE[0], "Qwen3-8B"))
    assert b"owner_busy" not in body and b'"content":"hi"' in body
    assert len(calls) == 2 and box_swaps(tiiny) == []


async def test_a_friend_who_hung_up_while_waiting_for_a_picture_leaves_the_line(owner, monkeypatch):
    monkeypatch.setattr(boxes, "HUNG_UP_POLL_S", 0.01)
    lane = owner.state.boxes
    held = await lane.gate("tiiny").admit_guest("eve")

    class Gone:
        async def is_disconnected(self) -> bool:
            return True

    assert await within(lane._guest_turn(lane.gate("tiiny"), "ana", Gone(), None)) is None
    assert lane.gate("tiiny").snapshot()["waiting"] == []
    lane.gate("tiiny").release_guest(held)


async def test_a_quiet_picker_box_is_put_back_by_the_watcher(owner, door, picker, tiiny, quick):
    owner_away(owner)
    async with talk(door) as g:
        await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False), headers=LOGIN))
        lane = owner.state.boxes
        lane._guest_at["tiiny"] -= 3600
        await within(lane._restore_when_quiet(sleep=lambda _s: asyncio.sleep(0)))
    assert sorted(r["model_id"] for r in tiiny.running) == ["Ornith-1.0-35B", "Qwen-Image"]
    assert lane._swapped == {}


async def test_the_owners_any_local_gets_his_model_back_a_listing_does_not(
    owner, door, picker, tiiny, quick
):
    owner_away(owner)
    async with talk(door) as g:
        await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False), headers=LOGIN))
    async with talk(owner) as c:
        await within(c.get("/v1/models", headers=OWNER))
        assert QWEN in [r["model_id"] for r in tiiny.running]  # a listing leaves the swap
        mine = await within(c.post(CHAT, json=chat(model="any-local", stream=False),
                                   headers=OWNER))  # fmt: skip
    assert mine.status_code == 200, mine.text
    assert sorted(r["model_id"] for r in tiiny.running) == ["Ornith-1.0-35B", "Qwen-Image"]


async def test_a_picker_on_an_idle_box_gets_its_speech_models_back_and_no_chat_model(
    owner, door, picker, tiiny, quick
):
    idle(tiiny)  # the box runs only its image model, and no chat model was seen there
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
        assert response.status_code == 200, response.text
        tiiny.running = [r for r in tiiny.running if r["model_id"] != "Qwen-Image"]  # evicted
        await owner.state.boxes.restore(read_boxes()["tiiny"])
    assert [r["model_id"] for r in tiiny.running] == ["Qwen-Image"]


# -- a whole reply from a Tiiny is fetched as a stream -----------------------------------
# The box cuts a non-streamed reply at 600 s (measured 2026-11-26) and never a streamed one.


def delta(piece: dict, finish: str | None = None, **top) -> dict:
    return {"id": "c1", "created": 7, "model": QWEN,
            "choices": [{"index": 0, "delta": piece, "finish_reason": finish}], **top}  # fmt: skip


def sent_chat(tiiny: Tiiny) -> dict:
    (sent,) = [r for r in tiiny.seen if r.url.path == CHAT]
    return json.loads(sent.content)


async def test_a_whole_reply_is_streamed_from_the_box_and_assembled(owner, tiiny, box_on):
    tiiny.run(QWEN)
    usage = {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
    tiiny.script = [
        delta({"role": "assistant", "content": ""}),
        delta({"reasoning_content": "hm "}),
        delta({"content": "Hel"}),
        delta({"content": "lo"}),
        delta({}, "stop", usage=usage, timings={"predicted_per_second": 22.0}),
        "data: [DONE]",
    ]
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert sent_chat(tiiny)["stream"] is True
    assert sent_chat(tiiny)["stream_options"] == {"include_usage": True}
    assert response.status_code == 200
    answer = response.json()
    assert answer["object"] == "chat.completion"
    (choice,) = answer["choices"]
    assert choice["message"]["content"] == "Hello"
    assert choice["message"]["reasoning_content"] == "hm "
    assert choice["finish_reason"] == "stop" and answer["usage"] == usage
    (row,) = [r for r in owner.state.store.exchanges() if r["upstream"].endswith(f"#{QWEN}")]
    assert row["status"] == 200 and json.loads(row["response_body"]) == answer
    assert json.loads(row["request_body"])["stream"] is True  # what the box was sent


async def test_a_whole_reply_joins_tool_call_pieces_by_index(owner, tiiny, box_on):
    tiiny.run(QWEN)
    call = {"index": 0, "id": "call_1", "type": "function"}
    tiiny.script = [
        delta({"tool_calls": [{**call, "function": {"name": "get_", "arguments": ""}}]}),
        delta({"tool_calls": [{"index": 0, "function": {"name": "time", "arguments": '{"tz":'}}]}),
        delta({"tool_calls": [{"index": 0, "function": {"arguments": '"UTC"}'}}]}, "tool_calls"),
        "data: [DONE]",
    ]
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    (made,) = choice["message"]["tool_calls"]
    assert made["id"] == "call_1"
    assert made["function"] == {"name": "get_time", "arguments": '{"tz":"UTC"}'}


async def test_an_error_inside_the_box_stream_is_a_502_and_stored_as_an_error(
    owner, tiiny, box_on
):
    tiiny.run(QWEN)
    tiiny.script = [delta({"content": "par"}), 'data: {"error":{"message":"out of memory"}}']
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
        again = await within(c.post(CHAT, json=box_chat(stream=False), headers=OWNER))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "box_stream_error"
    assert again.status_code == 502  # the box's slot was handed back, not held
    rows = [r for r in owner.state.store.exchanges() if r["upstream"].endswith(f"#{QWEN}")]
    assert len(rows) == 2 and all("out of memory" in r["error"] for r in rows)


async def test_a_streamed_caller_still_gets_the_box_stream_untouched(owner, tiiny, box_on):
    tiiny.run(QWEN)
    async with talk(owner) as c:
        response = await within(c.post(CHAT, json=box_chat(), headers=OWNER))
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content.endswith(b"data: [DONE]\n\n")
    assert "stream_options" not in sent_chat(tiiny)


@pytest.fixture
def fixed(sharing_file, box_on, tiiny):
    """Not a picker: the owner names the model every friend gets, `guest_model`."""
    guests = {"friend@github": {"daily_tokens": None}}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests,
                                        "guest_model": QWEN}))


async def test_a_friend_without_pick_models_is_listed_only_the_guest_model(door, fixed, tiiny):
    # Owner, 2026-12-22: only he selects; the others just get the Qwen.
    async with talk(door) as g:
        answer = await within(g.get("/v1/models", headers=LOGIN))
    listed = [m["id"] for m in answer.json()["data"]]
    assert listed == ["Qwen3-8B"]


async def test_a_picker_still_sees_every_model_when_a_guest_model_is_set(
    door, fixed, tiiny, sharing_file
):
    guests = {"friend@github": {"daily_tokens": None, "pick_models": True}}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests,
                                        "guest_model": QWEN}))
    async with talk(door) as g:
        answer = await within(g.get("/v1/models", headers=LOGIN))
    listed = [m["id"] for m in answer.json()["data"]]
    assert listed[:2] == ["Ornith-1.0-35B", "Qwen3-8B"]


async def test_a_friend_gets_the_guest_model_once_the_owner_has_left_the_box(
    owner, door, fixed, tiiny, quick
):
    owner_away(owner)
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Ornith-1.0-35B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 200, response.text
    assert [r["model_id"] for r in tiiny.running] == ["Qwen-Image", QWEN]
    sent = [json.loads(r.content)["model"] for r in tiiny.seen
            if r.url.path.endswith("/chat/completions")]
    assert sent and set(sent) == {QWEN}


async def test_a_friend_never_evicts_the_model_the_owner_is_using(
    owner, door, fixed, tiiny, sharing_file
):
    sharing = json.loads(sharing_file.read_text())
    sharing_file.write_text(json.dumps({**sharing, "queue_wait_s": 1}))
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="Qwen3-8B", stream=False),
                                       headers=LOGIN))  # fmt: skip
    # Nothing keeps an unstreamed request alive, so its wait ends.
    assert response.status_code == 503 and "queue_timeout" in response.text
    assert box_swaps(tiiny) == []


def lend(sharing_file, **extra) -> None:
    guests = {"friend@github": {"daily_tokens": None}}
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "guests": guests,
                                        **extra}))


async def test_a_friend_naming_the_cards_model_never_gets_the_card(door, fixed, llama):
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="model-a", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_shared"
    assert llama.chats == []


@pytest.mark.parametrize("gone", ["not-installed", UNCENSORED])
async def test_a_guest_model_the_box_cannot_serve_lists_nothing_and_never_falls_to_the_card(
    door, box_on, tiiny, llama, sharing_file, gone
):
    tiiny.installed.append({"id": UNCENSORED, "type": "main", "context_window": 262144})
    lend(sharing_file, guest_model=gone)
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
        response = await within(g.post(CHAT, json=chat(model="x", stream=False), headers=LOGIN))
    assert listed == []
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_shared"
    assert llama.chats == [] and chats_sent(tiiny) == []


async def test_a_guest_model_that_is_the_cards_model_is_listed_and_served_by_the_card(
    door, box_on, tiiny, llama, sharing_file
):
    lend(sharing_file, guest_model="model-a")
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
        response = await within(g.post(CHAT, json=chat(model="model-a", stream=False),
                                       headers=LOGIN))  # fmt: skip
    assert [m["id"] for m in listed] == ["model-a"]
    assert response.status_code == 200 and len(llama.chats) == 1
    assert chats_sent(tiiny) == []


async def test_a_friend_whose_guest_model_is_the_cards_unloaded_one_gets_nothing(
    door, box_on, tiiny, llama, sharing_file
):
    # The card lists two models and runs model-a; the guest model is model-b, not loaded.
    lend(sharing_file, models=["model-a", "model-b"], guest_model="model-b")
    async with talk(door) as g:
        response = await within(g.post(CHAT, json=chat(model="x", stream=False), headers=LOGIN))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_shared"
    assert llama.chats == []


async def test_a_guest_model_written_with_gguf_matches_the_box_model(
    door, box_on, tiiny, sharing_file
):
    lend(sharing_file, guest_model="Qwen3-8B.gguf")
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert [m["id"] for m in listed] == ["Qwen3-8B"]


@pytest.mark.parametrize("given", ["Foo.gguf", "Foo", "foo.GGUF"])
async def test_a_guest_model_matches_a_box_id_ending_in_gguf_with_or_without_the_suffix(
    door, box_on, tiiny, sharing_file, given
):
    tiiny.installed.append({"id": "Foo.gguf", "type": "main", "context_window": 4096})
    lend(sharing_file, guest_model=given)
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert [m["id"].lower().removesuffix(".gguf") for m in listed] == ["foo"]


async def test_a_guest_model_is_an_exact_match_never_a_prefix(door, box_on, tiiny, sharing_file):
    tiiny.installed.append({"id": "Foo.gguf", "type": "main", "context_window": 4096})
    lend(sharing_file, guest_model="Fo")
    async with talk(door) as g:
        listed = (await within(g.get("/v1/models", headers=LOGIN))).json()["data"]
    assert listed == []
