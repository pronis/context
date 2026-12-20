"""Images through the box lane: the owner's Tiiny draws for the owner's own phone engine and for
the guests he lends images and the box to (`POST /v1/images/generations`, OpenAI-shaped)."""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

import tests.test_box_lane as lane
from context.boxes import PNG_MAGIC
from context.guests import create_guest_app, read_sharing
from context.own import OwnerDoor
from tests.test_box_lane import CHAT, KEY, OWNER, QWEN, Tiiny, box_chat
from tests.test_guest_door import LOGIN, SHARING, chat, talk, within

OWNER_LOGIN = {"tailscale-user-login": "Owner@github"}
IMAGES = "/v1/images/generations"
GENERATE = "/v1/image/generate"  # the box's native route: raw PNG bytes
ZIMAGE = "Tongyi-MAI/Z-Image-Turbo"
PNG = PNG_MAGIC + b"\x00" * 16


class DrawingTiiny(Tiiny):
    """The fake Tiiny with its image route, as the real one answered 2026-11-11: a model not
    running is a 404 until started, a drawing is raw PNG bytes."""

    def __init__(self) -> None:
        super().__init__()
        self.picture = PNG
        self.drawing = asyncio.Event()  # set once an image is in flight
        self.hold = False  # an image waits for `go` while true

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != GENERATE:
            return await super().handle_async_request(request)
        request.read()
        self.seen.append(request)
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"code": 401, "msg": "Unauthorized"})
        model = json.loads(request.content)["model"]
        if model not in [r["model_id"] for r in self.running]:
            return httpx.Response(404, json={"error": {"message": f'"{model}" is not loaded.',
                                                       "type": "model_not_found", "code": 404}})
        self.drawing.set()
        if self.hold:
            await self.go.wait()
        return httpx.Response(200, content=self.picture)


@pytest.fixture
def tiiny() -> DrawingTiiny:
    return DrawingTiiny()


box_on, door, lent, llama, owner = lane.box_on, lane.door, lane.lent, lane.llama, lane.owner


@pytest.fixture
def own_door(owner, tailnet_status):
    """The door as the owner's own phone engine reaches it: sharing off, he is not a guest."""
    tailnet_status.update({"Self": {"DNSName": "hai.tail1234.ts.net.", "UserID": 1},
                           "User": {"1": {"LoginName": "Owner@github"}}})  # fmt: skip
    s = owner.state
    return create_guest_app(s.config, s.gate, s.client, boxes=s.boxes,
                            owner=OwnerDoor(s.config, s.gate, s.client, s.boxes, s.tailnet))


def drawn(tiiny: DrawingTiiny) -> list[httpx.Request]:
    return [r for r in tiiny.seen if r.url.path == GENERATE]


@pytest.fixture
def images_lent(sharing_file, box_on, tiiny):
    sharing_file.write_text(json.dumps({**SHARING, "boxes": ["tiiny"], "images": True}))
    tiiny.run(ZIMAGE)


async def test_the_owner_gets_a_png_made_by_the_box_model(owner, own_door, tiiny, box_on):
    tiiny.run(ZIMAGE)
    async with talk(own_door) as c:
        response = await within(c.post(IMAGES, headers=OWNER_LOGIN, json={
            "model": "dall-e-3", "prompt": "a cat", "size": "512x512"}))
    assert response.status_code == 200
    assert base64.b64decode(response.json()["data"][0]["b64_json"]) == PNG
    assert isinstance(response.json()["created"], int)
    (sent,) = drawn(tiiny)
    body = json.loads(sent.content)
    assert (body["model"], body["prompt"], body["width"], body["height"]) == (
        ZIMAGE, "a cat", 512, 512)
    assert isinstance(body["seed"], str)
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert owner.state.boxes.gate("tiiny")._owners == 0


async def test_a_model_not_running_is_started_then_draws(own_door, tiiny, box_on):
    async with talk(own_door) as c:
        response = await within(c.post(IMAGES, headers=OWNER_LOGIN, json={"prompt": "a cat"}))
    assert response.status_code == 200
    assert any(r.url.path.endswith("/launch") and "Z-Image" in r.url.path for r in tiiny.seen)
    assert len(drawn(tiiny)) == 2  # refused once, then drawn


async def test_an_answer_that_is_no_png_is_a_box_error(own_door, tiiny, box_on):
    tiiny.run(ZIMAGE)
    tiiny.picture = b"<html>nope</html>"
    async with talk(own_door) as c:
        response = await within(c.post(IMAGES, headers=OWNER_LOGIN, json={"prompt": "a cat"}))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "box_error"


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": "x" * 2001},
        {"prompt": "x", "size": "500x500"},
        {"prompt": "x", "size": "1552x1536"},
        {"prompt": "x", "size": "big"},
        {"prompt": "x", "n": 2},
        {"prompt": "x", "response_format": "url"},
    ],
)
async def test_a_bad_image_request_is_refused_before_the_box(own_door, tiiny, box_on, body):
    tiiny.run(ZIMAGE)
    async with talk(own_door) as c:
        response = await within(c.post(IMAGES, headers=OWNER_LOGIN, json=body))
    assert response.status_code in (400, 413)
    assert not drawn(tiiny)


async def test_the_largest_size_the_box_takes_is_passed_on(own_door, tiiny, box_on):
    tiiny.run(ZIMAGE)
    async with talk(own_door) as c:
        response = await within(c.post(IMAGES, headers=OWNER_LOGIN, json={
            "prompt": "x", "size": "1536x1536"}))
    assert response.status_code == 200


async def test_a_guest_gets_no_image_unless_the_owner_lends_them(door, lent, tiiny):
    tiiny.run(ZIMAGE)  # the box is lent, `images` is not set: off by default
    async with talk(door) as g:
        response = await within(g.post(IMAGES, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "images_not_shared"
    assert not drawn(tiiny)


async def test_a_guest_gets_no_image_when_the_box_is_not_lent(door, box_on, tiiny, sharing_file):
    sharing_file.write_text(json.dumps({**SHARING, "images": True}))
    async with talk(door) as g:
        response = await within(g.post(IMAGES, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 403
    assert not drawn(tiiny)


async def test_a_guest_with_images_and_the_box_lent_gets_a_png(door, images_lent, tiiny):
    async with talk(door) as g:
        response = await within(g.post(IMAGES, headers=LOGIN, json={"prompt": "x"}))
    assert response.status_code == 200
    assert base64.b64decode(response.json()["data"][0]["b64_json"]) == PNG


async def test_an_image_holds_the_box_and_a_chat_waits_for_it(owner, door, images_lent, tiiny):
    tiiny.hold = True
    tiiny.run(QWEN)
    async with talk(door) as g:
        image = asyncio.ensure_future(g.post(IMAGES, headers=LOGIN, json={"prompt": "x"}))
        await within(tiiny.drawing.wait())
        # An owner chat to the box is not held by the gate, but a guest's chat is.
        guest = asyncio.ensure_future(g.post(
            "/v1/chat/completions", json=chat(model="Qwen3-8B"), headers=LOGIN))
        await asyncio.sleep(0.1)
        assert not guest.done()
        tiiny.go.set()
        assert (await within(image)).status_code == 200
        assert (await within(guest)).status_code == 200


async def test_an_image_waits_for_the_owner_chat_on_the_box(owner, door, images_lent, tiiny):
    tiiny.run(QWEN)
    async with talk(owner) as o, talk(door) as g:
        first = asyncio.ensure_future(o.post(CHAT, json=box_chat("slow", model=QWEN),
                                             headers=OWNER))
        await asyncio.sleep(0.05)
        image = asyncio.ensure_future(g.post(IMAGES, headers=LOGIN, json={"prompt": "x"}))
        await asyncio.sleep(0.1)
        assert not image.done()
        tiiny.go.set()
        assert (await within(first)).status_code == 200
        assert (await within(image)).status_code == 200


async def test_a_stranger_gets_no_image(door, images_lent, tiiny):
    async with talk(door) as g:
        nobody = await within(g.post(IMAGES, json={"prompt": "x"}))
    assert nobody.status_code == 401
    assert not drawn(tiiny)


async def test_the_owners_engine_gets_a_png_from_the_box_plugged_in_here(owner, tiiny, box_on):
    # The desktop engine's image_generate posts to this proxy, not to a door (2026-11-14).
    tiiny.run(ZIMAGE)
    async with talk(owner) as c:
        response = await within(c.post(IMAGES, headers=OWNER, json={"prompt": "a cat"}))
        stranger = await within(c.post(IMAGES, json={"prompt": "a cat"}))
    assert response.status_code == 200, response.text
    assert base64.b64decode(response.json()["data"][0]["b64_json"]) == PNG
    assert len(drawn(tiiny)) == 1
    assert stranger.status_code == 401


async def test_an_image_a_job_asks_for_waits_as_background(owner, tiiny, box_on, monkeypatch):
    """An image counts as the owner's only when a person sent it: a job's takes the gate as
    background and the box's full rest (2026-12-12, nothing counts as him by default)."""
    from tests.test_box_speech import BACKGROUND, spy_slot

    tiiny.run(ZIMAGE)
    asked = spy_slot(owner, monkeypatch)
    gate = owner.state.boxes.gate("tiiny")
    owners = []
    real = gate.owner_start
    monkeypatch.setattr(gate, "owner_start", lambda *a, **k: owners.append(1) or real(*a, **k))
    async with talk(owner) as c:
        response = await within(c.post(IMAGES, headers={**OWNER, **BACKGROUND},
                                       json={"prompt": "a cat"}))  # fmt: skip
    assert response.status_code == 200
    assert (asked, owners) == ([False], [])


def with_media_cap(sharing_file, cap) -> None:
    kept = json.loads(sharing_file.read_text())
    sharing_file.write_text(json.dumps({**kept, "daily_media": cap}))


async def test_images_count_per_login_and_stop_at_the_media_cap(
    door, images_lent, tiiny, sharing_file
):
    with_media_cap(sharing_file, 2)
    async with talk(door) as g:
        seen = [await within(g.post(IMAGES, headers=LOGIN, json={"prompt": "x"})) for _ in range(3)]
        other = await within(g.post(IMAGES, json={"prompt": "x"}, headers={
            "tailscale-user-login": "other@github"}))

    assert [r.status_code for r in seen] == [200, 200, 429]
    assert seen[2].json()["error"]["code"] == "daily_media_cap"
    assert "cap reached" in seen[2].json()["error"]["message"]
    assert len(drawn(tiiny)) == 2  # the refused one never reached the box
    assert other.status_code == 403  # not a guest: refused before any count
    # the day's token cap never saw them
    assert door.state.usage.spent_today(LOGIN["tailscale-user-login"]) == 0


def test_the_media_cap_defaults_to_fifty_and_ignores_nonsense(sharing_file):
    sharing_file.write_text(json.dumps({**SHARING, "daily_media": "lots"}))
    assert read_sharing().daily_media == 50
    sharing_file.write_text(json.dumps({**SHARING, "daily_media": 3}))
    assert read_sharing().daily_media == 3
