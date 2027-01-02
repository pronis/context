"""A picture drawn from pictures: `images` on `POST /v1/images/generations` goes to the box's
edit model, a request with none to its text-to-image model as before."""

# ruff: noqa: F811  (the imported fixtures are named in the signatures)
from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import replace

import httpx
import pytest

import context.boxes as boxes
import tests.test_box_lane as lane
import tests.test_own_boxes as own
from tests.test_box_images import (  # noqa: F401  (fixtures)
    GENERATE,
    IMAGES,
    KEY,
    OWNER,
    OWNER_LOGIN,
    PNG,
    ZIMAGE,
    DrawingTiiny,
    own_door,
)
from tests.test_guest_door import LOGIN, SHARING, talk, within
from tests.test_own_boxes import tiiny_not_here
from tests.test_pictures import jpeg, png, uri

box_on, door, llama, owner = lane.box_on, lane.door, lane.llama, lane.owner
mine, net, tailnet, their_door, their_model, theirs = (
    own.mine, own.net, own.tailnet, own.their_door, own.their_model, own.theirs)
EDIT = "Qwen/Qwen-Image-2.1"
EDIT_PATH = "/v1/image/generate/stream"
EDITED = PNG + b"edited"
LIMIT = 20_000
FIRST, SECOND = uri(png(640, 480)), uri(jpeg(832, 480), "jpeg")


def event(name: str, **data) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


DONE = event("completed", image="data:image/png;base64," + base64.b64encode(EDITED).decode())


class EditingTiiny(DrawingTiiny):
    """The drawing Tiiny with Qwen-Image's stream route: a model not running is a 404 until
    started, and the finished picture is a data URI in the `completed` event."""

    def __init__(self) -> None:
        super().__init__()
        self.installed += [{"id": ZIMAGE, "type": "image"}, {"id": EDIT, "type": "image"}]
        self.stream = event("start") + DONE + event("end")

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != EDIT_PATH:
            return await super().handle_async_request(request)
        request.read()
        self.seen.append(request)
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"code": 401, "msg": "Unauthorized"})
        model = json.loads(request.content)["model"]
        if model not in [r["model_id"] for r in self.running]:
            return httpx.Response(404, json={"error": {"message": f'"{model}" is not loaded.'}})
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=self.stream.encode())


@pytest.fixture
def tiiny() -> EditingTiiny:
    return EditingTiiny()


@pytest.fixture
def config(config):
    return replace(config, video_image_max_bytes=LIMIT, video_media_cache_s=0.0)


def sent_to(tiiny: EditingTiiny, path: str) -> list[dict]:
    return [json.loads(r.content) for r in tiiny.seen if r.url.path == path]


async def draw(app, headers=OWNER, **body):
    async with talk(app) as c:
        return await within(c.post(IMAGES, headers=headers, json={"prompt": "at dusk", **body}))


async def media(app, headers=OWNER) -> dict:
    async with talk(app) as c:
        return (await within(c.get("/v1/models?shared=only", headers=headers))).json()["media"]


async def test_pictures_go_to_the_edit_model_and_none_to_the_other(owner, tiiny, box_on):
    tiiny.run(EDIT)
    tiiny.run(ZIMAGE)
    answer = await draw(owner, images=[FIRST, SECOND], size="1024x768")
    assert answer.status_code == 200, answer.text
    assert base64.b64decode(answer.json()["data"][0]["b64_json"]) == EDITED
    (body,) = sent_to(tiiny, EDIT_PATH)
    assert (body["model"], body["prompt"], body["images"], body["width"], body["height"]) == (
        EDIT, "at dusk", [FIRST, SECOND], 1024, 768)
    assert not sent_to(tiiny, GENERATE)

    for none in ({}, {"images": []}, {"images": None}):
        assert (await draw(owner, **none)).status_code == 200
    assert [b["model"] for b in sent_to(tiiny, GENERATE)] == [ZIMAGE] * 3
    assert len(sent_to(tiiny, EDIT_PATH)) == 1


async def test_an_edit_model_not_running_is_started(own_door, tiiny, box_on):
    answer = await draw(own_door, OWNER_LOGIN, images=[FIRST])
    assert answer.status_code == 200, answer.text
    assert any(r.url.path.endswith("/launch") and "Qwen-Image-2.1" in r.url.path
               for r in tiiny.seen)  # fmt: skip


async def test_a_box_without_the_edit_model_says_so_and_draws_nothing(owner, tiiny, box_on):
    tiiny.installed = [r for r in tiiny.installed if r["id"] != EDIT]
    tiiny.run(ZIMAGE)
    answer = await draw(owner, images=[FIRST])
    assert (answer.status_code, answer.json()["error"]["code"]) == (404, "no_edit_model")
    assert not sent_to(tiiny, GENERATE) and not sent_to(tiiny, EDIT_PATH)


@pytest.mark.parametrize("body, status", [
    ({"images": "data:image/png;base64,AA"}, 400),
    ({"images": [FIRST] * 11}, 400),
    ({"images": ["https://example.invalid/a.png"]}, 400),
    ({"images": [uri(png(8, 8)), "data:image/png;base64,bm9wZQ=="]}, 400),
    ({"images": [uri(png(8, 8) + b"\0" * LIMIT)]}, 413),
    ({"images": [FIRST], "size": "1040x1024"}, 400),  # a multiple of 16, not of 32
    ({"images": [FIRST], "size": "2048x2560"}, 400),
])  # fmt: skip
async def test_bad_pictures_are_refused_before_the_box(owner, tiiny, box_on, body, status):
    tiiny.run(EDIT)
    answer = await draw(owner, **body)
    assert answer.status_code == status, answer.text
    assert not sent_to(tiiny, EDIT_PATH)


async def test_a_long_request_without_pictures_keeps_its_small_limit(owner, tiiny, box_on):
    answer = await draw(owner, note="x" * 17_000)
    assert answer.status_code == 413
    assert not sent_to(tiiny, GENERATE)


@pytest.mark.parametrize("stream", [
    event("start") + event("error", message="out of memory"),
    event("start") + event("end"),
    event("completed", image="data:image/png;base64,bm9wZQ=="),
    "data: {nonsense\n\n",
])  # fmt: skip
async def test_a_render_that_ends_without_a_picture_is_a_box_error(owner, tiiny, box_on, stream):
    tiiny.run(EDIT)
    tiiny.stream = stream
    answer = await draw(owner, images=[FIRST])
    assert (answer.status_code, answer.json()["error"]["code"]) == (502, "box_error")


async def test_the_listing_says_whether_pictures_are_taken(owner, own_door, tiiny, box_on):
    assert (await media(owner))["image"].get("references") is True
    assert (await media(own_door, OWNER_LOGIN))["image"].get("references") is True
    tiiny.installed = [r for r in tiiny.installed if r["id"] != EDIT]
    assert (await media(owner))["image"].get("references") is None


@pytest.mark.parametrize("films, status, taken", [(False, 403, None), (True, 200, True)])
async def test_a_guest_draws_from_pictures_only_when_lent_the_boxs_long_jobs(
    door, tiiny, box_on, sharing_file, films, status, taken
):
    """The edit model pushes the owner's chat model off the box, as a video does."""
    login = LOGIN["tailscale-user-login"]
    guests = {login: {"daily_tokens": 1000, "videos": films}}
    sharing_file.write_text(json.dumps(
        {**SHARING, "guests": guests, "boxes": ["tiiny"], "images": True}))
    tiiny.run(ZIMAGE)
    answer = await draw(door, LOGIN, images=[FIRST])
    assert answer.status_code == status, answer.text
    if not films:
        assert answer.json()["error"]["code"] == "pictures_not_shared"
    assert (await media(door, LOGIN))["image"].get("references") is taken
    assert (await draw(door, LOGIN)).status_code == 200  # words alone stay lent either way


async def test_pictures_reach_the_box_on_the_owners_other_computer(
    mine, net, tiiny, boxes_file, tmp_path
):
    boxes_file.write_text(json.dumps({"boxes": {"tiiny": {"url": "http://172.16.7.177"}}}))
    (tmp_path / "credentials").mkdir(exist_ok=True)
    (tmp_path / "credentials" / "box-tiiny").write_text(KEY + "\n")
    tiiny_not_here(net)
    tiiny.run(EDIT)
    answer = await draw(mine, images=[FIRST])
    assert answer.status_code == 200, answer.text
    assert sent_to(tiiny, EDIT_PATH)[0]["images"] == [FIRST]
    assert (await media(mine))["image"].get("references") is True


async def test_a_drawing_that_never_ends_is_given_up_on(owner, own_door, tiiny, box_on,
                                                        monkeypatch):
    """A read timeout starts again at every byte; the whole drawing has a limit too."""
    monkeypatch.setattr(boxes, "IMAGE_TIMEOUT", httpx.Timeout(0.1))
    tiiny.hold = True
    async with talk(own_door) as c:
        response = await asyncio.wait_for(c.post(
            "/v1/images/generations", headers=OWNER_LOGIN, json={"prompt": "a fox"}), 5)
    assert (response.status_code, response.json()["error"]["code"]) == (504, "image_timeout")
    assert owner.state.boxes.gate("tiiny").counts()["owner_requests"] == 0
