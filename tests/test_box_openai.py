"""A bare OpenAI-compatible server on the tailnet as a box (`kind: "openai"`): plain
`/v1/models` and `/v1/chat/completions` only, its URL the same `https://*.ts.net` check a
friend's remote passes, never the Tiiny's USB range."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from hai_context.app import create_app
from hai_context.auth import GATEWAY, SURFACE
from hai_context.boxes import read_boxes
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


@pytest.fixture
def box_on(boxes_file):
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
